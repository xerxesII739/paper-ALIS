#!/usr/bin/env python3
"""
One command for the whole method: run every model, build every summary, then run
every offline analysis.

    python run_all.py                    # main roster (7 models), summarize, analyses
    python run_all.py --ablation         # main roster + reasoning-effort ablation runs
    python run_all.py --sampling         # main roster + sampling re-run of the thinking models
    python run_all.py --only gpt5nano gemini35flashlite
    python run_all.py --skip qwen deepseek
    python run_all.py --report-only      # no API calls: rebuild every table, analysis and figure
    python run_all.py --report-only --no-analysis   # summaries only (pandas + numpy)
    python run_all.py --limit 3          # smoke test, writes to results/smoke/ only
    python run_all.py --check            # check packages, keys and Ollama; runs nothing

Works from any working directory. Runs that are already complete are skipped
without loading the dataset; incomplete runs are resumed. Runs whose backend is
not available (no Ollama server, missing API key) are skipped with a message
instead of failing the whole pipeline.

Stages: (1) model runs (skipped with --report-only), (2) summarize.py, (3) analyses,
in this fixed order, each as its own process from this folder and none calling an API:
  tools/rejudge.py validate        -> results/judge_validation.txt
  tools/judge_retest.py --report   -> results/judge_retest_summary.txt (saved replies only)
  tools/paired_tests.py            -> results/paired_tests.txt
  tools/paper_figures.py           -> results/paper_figures/
The analyses need requests, openpyxl and matplotlib (see requirements.txt); skip them
with --no-analysis. tools/check_logged_effort.py calls the OpenAI API and is never run
here.

Exit code: 0 when the summary and every analysis were written (incomplete runs are reported as
warnings); 1 if an analysis fails or a package it needs is missing; with --strict,
also 1 if any requested run is still incomplete. Safe to
call from a team-level orchestrator:

    subprocess.run([sys.executable, "methods/01_self_verification_eval/run_all.py"], check=True)

Environment variables (set in the shell, or in a .env file in this folder; see
.env.example):
  ANTHROPIC_API_KEY   judge, needed for any run that still has problems to do
  OPENAI_API_KEY      gpt5nano runs
  GEMINI_API_KEY      gemini35flashlite runs (GOOGLE_API_KEY also accepted)
  OLLAMA_URL          optional, default http://localhost:11434/api/generate
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import config as C  # noqa: E402


def csv_status(path):
    """(rows, unique ids) in an existing results CSV, or (0, 0)."""
    if not os.path.exists(path):
        return 0, 0
    try:
        ids = pd.read_csv(path, usecols=["unique_id"])["unique_id"]
        return len(ids), ids.nunique()
    except Exception:  # noqa: BLE001
        return 0, 0


RUN_PACKAGES = {"all": [("sympy", "sympy"), ("datasets", "datasets"), ("requests", "requests"),
                         ("anthropic", "anthropic")],
                 "openai": [("openai", "openai")], "google": [("google.genai", "google-genai")],
                 "ollama": []}


def missing_packages(backend):
    import importlib
    missing = []
    for mod, pip_name in RUN_PACKAGES["all"] + RUN_PACKAGES.get(backend, []):
        try:
            importlib.import_module(mod)
        except Exception:  # noqa: BLE001
            missing.append(pip_name)
    return missing


def backend_problem(spec):
    """None if the run can start here, else a human-readable reason."""
    missing = missing_packages(spec["backend"])
    if missing:
        return f"missing package(s) {', '.join(missing)}: pip install -r requirements.txt"
    if not os.environ.get("ANTHROPIC_API_KEY") and C.USE_EXTERNAL_JUDGE:
        return "ANTHROPIC_API_KEY not set (needed for the judge)"
    b = spec["backend"]
    if b == "openai" and not os.environ.get("OPENAI_API_KEY"):
        return "OPENAI_API_KEY not set"
    if b == "google" and not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        return "GEMINI_API_KEY not set"
    if b == "ollama":
        import requests
        tags = C.OLLAMA_URL.replace("/api/generate", "/api/tags")
        try:
            names = [m["name"] for m in requests.get(tags, timeout=5).json().get("models", [])]
        except Exception:  # noqa: BLE001
            return f"Ollama not reachable at {C.OLLAMA_URL}"
        if spec["model_name"] not in names:
            return f"Ollama model '{spec['model_name']}' not pulled (ollama pull {spec['model_name']})"
    return None


# Offline analyses run after summarize.py, in this order: (label, command relative to this
# folder, packages it needs as (module, pip name), what it writes). None of them calls an
# API: judge_retest.py only reports saved replies with --report, and stdin is closed, so
# a confirmation prompt can never be answered.
ANALYSES = [
    ("judge validation", ["tools/rejudge.py", "validate"],
     [("requests", "requests"), ("openpyxl", "openpyxl")], "results/judge_validation.txt"),
    ("judge test-retest", ["tools/judge_retest.py", "--report"],
     [("requests", "requests")], "results/judge_retest_summary.txt"),
    ("paired tests", ["tools/paired_tests.py"],
     [("requests", "requests")], "results/paired_tests.txt"),
    ("paper figures", ["tools/paper_figures.py"],
     [("matplotlib", "matplotlib")], "results/paper_figures/"),
]


def run_analyses():
    """Run every offline analysis in order; 0 if all succeed, 1 at the first failure."""
    import importlib
    import time
    print(f"\n{'#' * 70}\nANALYSES\n{'#' * 70}")
    missing = {}
    for label, _, packages, _ in ANALYSES:
        for mod, pip_name in packages:
            try:
                importlib.import_module(mod)
            except Exception:  # noqa: BLE001
                missing.setdefault(pip_name, []).append(label)
    if missing:
        for pip_name, labels in missing.items():
            print(f"[missing] {pip_name} (needed for {', '.join(labels)})")
        print("Install with: pip install -r requirements.txt   (or skip this stage with --no-analysis)")
        return 1
    # UTF-8 so the tools can print non-ASCII characters into a pipe on Windows too.
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    for i, (label, cmd, _, output) in enumerate(ANALYSES, 1):
        start = time.time()
        proc = subprocess.run([sys.executable] + cmd, cwd=SCRIPT_DIR, env=env,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        took = time.time() - start
        if proc.returncode != 0:
            tail = proc.stdout.strip().splitlines()[-40:]
            print(f"[failed] {i}/{len(ANALYSES)} {label}: python {' '.join(cmd)} exited with "
                  f"code {proc.returncode} after {took:.1f} s; last output:")
            print("\n".join("    " + line for line in tail))
            return 1
        written = os.path.exists(os.path.join(SCRIPT_DIR, output)) and os.path.getmtime(
            os.path.join(SCRIPT_DIR, output)) >= start - 1
        note = "" if written or output.endswith("/") else "  (warning: file not updated)"
        print(f"[ok] {i}/{len(ANALYSES)} {label:<18} {took:6.1f} s  -> {output}{note}")
    return 0


def check_environment(keys):
    """
    Print what this machine can run. Exit code 0 when the summaries can be rebuilt and
    every requested run is either complete or ready to start; 1 otherwise.
    """
    import importlib
    import platform
    print(f"Python {platform.python_version()} ({sys.executable})")
    ok = sys.version_info >= (3, 10)
    if not ok:
        print("  [problem] Python 3.10 or newer is needed")
    for mod, pip_name, needed_for in [
            ("pandas", "pandas", "everything"), ("numpy", "numpy", "everything"),
            ("sympy", "sympy", "answer checking"), ("requests", "requests", "model runs, rejudge.py"),
            ("datasets", "datasets", "loading MATH500"), ("anthropic", "anthropic", "the judge"),
            ("openai", "openai", "gpt5nano runs"), ("google.genai", "google-genai", "gemini runs"),
            ("openpyxl", "openpyxl", "rejudge.py validate (analysis stage)"),
            ("matplotlib", "matplotlib", "paper_figures.py (analysis stage)")]:
        try:
            m = importlib.import_module(mod)
            print(f"  [ok] {pip_name} {getattr(m, '__version__', '')}")
        except Exception:  # noqa: BLE001
            print(f"  [missing] {pip_name} (needed for {needed_for}): pip install -r requirements.txt")
            if pip_name in ("pandas", "numpy"):
                ok = False
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        present = os.environ.get(var) or (var == "GEMINI_API_KEY" and os.environ.get("GOOGLE_API_KEY"))
        print(f"  [{'set' if present else 'not set'}] {var}")
    print(f"  OLLAMA_URL = {C.OLLAMA_URL}")
    print("Runs:")
    for key in keys:
        spec = C.resolve_run(key)
        rows, uniq = csv_status(spec["output_path"])
        if uniq >= C.SAMPLE_SIZE and rows == uniq:
            print(f"  [done] {key}: complete, nothing to run")
            continue
        reason = backend_problem(spec)
        ok = ok and reason is None
        print(f"  [{'ready' if reason is None else 'cannot run'}] {key}: {uniq}/{C.SAMPLE_SIZE} done"
              + (f" - {reason}" if reason else ""))
    print("Summaries only (python run_all.py --report-only --no-analysis) need just pandas and "
          "numpy;\nthe analysis stage also needs requests, openpyxl and matplotlib.")
    print("Result:", "OK" if ok else "something to fix (see above)")
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=C.ALL_RUN_KEYS, default=None)
    p.add_argument("--skip", nargs="+", choices=C.ALL_RUN_KEYS, default=[])
    p.add_argument("--ablation", action="store_true", help="also run the reasoning-effort ablation")
    p.add_argument("--sampling", action="store_true",
                   help="also run the sampling re-run of the thinking models")
    p.add_argument("--report-only", action="store_true",
                   help="no model calls: rebuild the summaries and run the analyses")
    p.add_argument("--no-analysis", action="store_true",
                   help="skip the offline analyses after the summary")
    p.add_argument("--limit", type=int, default=None, help="smoke test on the first N problems")
    p.add_argument("--strict", action="store_true", help="exit 1 if any requested run is incomplete")
    p.add_argument("--check", action="store_true",
                   help="check packages, API keys and Ollama for the requested runs; runs nothing")
    args = p.parse_args(argv)

    keys = args.only or (list(C.MODELS) + (list(C.ABLATION_RUNS) if args.ablation else [])
                         + (list(C.SAMPLING_RUNS) if args.sampling else []))
    keys = [k for k in keys if k not in args.skip]
    if args.check:
        return check_environment(keys)
    expected = args.limit or C.SAMPLE_SIZE

    incomplete = []
    if not args.report_only:
        for key in keys:
            spec = C.resolve_run(key)
            path = spec["output_path"]
            if args.limit:
                base, ext = os.path.splitext(spec["output_csv"])
                path = os.path.join(C.SMOKE_DIR, f"{base}_limit{args.limit}{ext}")
            rows, uniq = csv_status(path)
            if uniq >= expected and rows == uniq:
                print(f"[done] {key}: {uniq}/{expected} problems already in "
                      f"{os.path.relpath(path, SCRIPT_DIR)}")
                continue
            reason = backend_problem(spec)
            if reason:
                print(f"[skip] {key}: {uniq}/{expected} done, cannot run here: {reason}")
                incomplete.append(key)
                continue
            print(f"\n{'=' * 70}\n[run] {key} ({spec['model_name']}, {spec['reasoning_setting']}), "
                  f"{uniq}/{expected} done\n{'=' * 70}")
            cmd = [sys.executable, os.path.join(SCRIPT_DIR, "run_experiment.py"), "--model", key]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            subprocess.run(cmd, cwd=SCRIPT_DIR)
            rows, uniq = csv_status(path)
            if uniq < expected or rows != uniq:
                print(f"[incomplete] {key}: {uniq}/{expected} problems after this run "
                      f"(re-run to retry the missing ones)")
                incomplete.append(key)

    if args.limit:
        print("\nSmoke test finished (results/smoke/ is not included in the summaries).")
        return 1 if (args.strict and incomplete) else 0

    print(f"\n{'#' * 70}\nSUMMARY\n{'#' * 70}")
    import summarize
    main_rows, abl_rows = summarize.main()
    smp_path = os.path.join(C.RESULTS_DIR, "summary_sampling.csv")
    smp_rows = pd.read_csv(smp_path).replace({float("nan"): None}).to_dict("records") \
        if os.path.exists(smp_path) else []
    for r in main_rows + [x for x in abl_rows if x["group"] == "ablation"] + smp_rows:
        sc = "n/a" if r["score"] is None else f"{r['score']:.2f}"
        flag = "  (low n)" if r["score_low_n"] else ""
        print(f"  {r['model']:<24} {r['reasoning_setting']:<34} acc={r['accuracy'] * 100:5.1f}%  "
              f"score={sc}{flag}")

    # Report models that are present but not complete (e.g. a problem that never finished).
    for key in keys:
        spec = C.resolve_run(key)
        rows, uniq = csv_status(spec["output_path"])
        if 0 < uniq < C.SAMPLE_SIZE and key not in incomplete:
            print(f"[note] {key}: {uniq}/{C.SAMPLE_SIZE} problems in the results file")
            incomplete.append(key)
    print("\nFull tables: results/summary_report.md   Team format: results/team_summary.csv")
    if not args.no_analysis and run_analyses() != 0:
        return 1
    return 1 if (args.strict and incomplete) else 0


if __name__ == "__main__":
    sys.exit(main())
