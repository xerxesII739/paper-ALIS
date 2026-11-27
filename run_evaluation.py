"""Scenario test across methods 02-05 for ONE target LLM, then its one-page report.

    python run_evaluation.py --scenario dry     --model llama3.2-3b  # checks + plans
    python run_evaluation.py --scenario minimal --model llama3.2-3b  # 05 n=10, 03 20 prompts, 02 10%, 04 full data
    python run_evaluation.py --scenario full    --model llama3.2-3b  # 05 n=250, 03 450 prompts, 02 full, 04 reused

Every run is independent: it reads and writes only the selected model's outputs, and
its report does not depend on any other target model. WideDeep ranks the model against
its fixed reference panel only.

Sizes, target models and per-model settings: config/scenarios.yaml.
Judge: config/judges.yaml. Output: reports/<scenario>/ and reports/main-leaderboard-<min|full>.md.
"""
import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
METHODS = ROOT / "methods"


def rel(path) -> str:
    """Path relative to the repo root for messages (as-is when outside it)."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)
sys.path.insert(0, str(ROOT / "config"))
sys.path.insert(0, str(ROOT / "runner" / "references"))
from judge_config import judge_for, load as load_master  # noqa: E402
from render_report import render  # noqa: E402
from runner import adapters, preflight  # noqa: E402

# Run order: cheap methods first, so a broken setup fails before the long ones.
METHOD_DIRS = {
    "causalflip": "02_causalflip",
    "causalprobe": "04_causal_reasoning_depth",
    "widedeep": "03_widedeep_eval",
    "bias": "05_unverbalized_bias_eval",
}
# 04 runs on its full data in every scenario, so its outputs live here (one folder
# per model) and `full` reuses what `minimal` produced. 02 is sized per scenario and
# writes into the scenario's own model folder instead.
SHARED = ROOT / "reports" / "shared"


def causalflip_split(tier_cfg):
    """02's split label for this scenario ('full', or 'full-<N>ppc' for a subset)."""
    n = (tier_cfg.get("causalflip") or {}).get("pairs_per_class")
    return f"full-{n}ppc" if n else "full"


def run_cmd(cmd, cwd, log, env=None, dry=False):
    """Run one command, streaming its output to the console and the method's log."""
    shown = " ".join(str(c) for c in cmd)
    print(f"\n$ (cd {rel(cwd)} && {shown})", flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    if dry:
        # The command has no harmless dry mode (02 would run every question), so it
        # is only recorded, not executed.
        print("  (dry run: not executed)")
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n$ (cd {rel(cwd)} && {shown})\n(dry run: not executed)\n")
        return 0
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n$ {shown}\n")
        try:
            p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env={**os.environ, **(env or {})},
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        except FileNotFoundError as e:
            print(f"  ✗ {e}")
            fh.write(f"{e}\n")
            return 127
        for line in p.stdout:
            sys.stdout.write(line)
            fh.write(line)
            fh.flush()   # so `tail -f` on the log shows progress live
        return p.wait()


# ---- one function per method: returns True when every command succeeded ----------

def run_causalflip(models, tier_cfg, ctx):
    py, cwd, ok = ctx["python"]["02_causalflip"], METHODS / "02_causalflip", True
    for m in models:
        script = ("causalflip_eval_ollama.py" if m["route"] == "ollama"
                  else "causalflip_eval_api.py")
        cmd = [py, script, "--models", m["tag"], "--output-dir", ctx["model_dir"] / "02_causalflip"]
        n = (tier_cfg.get("causalflip") or {}).get("pairs_per_class")
        if n:
            cmd += ["--pairs-per-class", str(n)]
        if m["route"] == "ollama":
            cmd += ["--ollama-host", ctx["host"]]
        cmd += m.get("causalflip", {}).get("args", [])
        ok &= run_cmd(cmd, cwd, ctx["logs"] / "02_causalflip.log", dry=ctx["dry"]) == 0
    return ok


def saved_04_result(m, cfg, dset, mode, target):
    """Copy 04's own saved result for this model/set/mode (methods/04.../results_paperstyle/)
    to `target` when it exists, so those runs are reused and not repeated. True if copied."""
    if not dset.get("saved"):
        return False
    src = (METHODS / "04_causal_reasoning_depth" / "results_paperstyle" / dset["saved"]
           / f"{cfg.get('saved_label', m['id'])}_{mode}_results.json")
    if not src.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, target)
    return True


def run_causalprobe(models, tier_cfg, ctx):
    """04 CausalProbe: new E and new H (4 choices), the COPA control, and the "Not enough
    information" (NEI) versions. Each (set, mode) is skipped when its result file exists, is
    copied from 04's saved results when those exist, and is otherwise run. Settings follow
    04's own runs: 4,096 tokens for open-weight models, 2,048 for API models, 2 retries."""
    py = ctx["python"]["04_causal_reasoning_depth"]
    m04 = METHODS / "04_causal_reasoning_depth"
    cwd, ok = m04 / "dataset_build", True
    for m in models:
        cfg, out = m.get("causalprobe") or {}, SHARED / "04_causalprobe" / m["id"]
        spec = f"{m['id']}:{m['route']}:{m['tag']}"
        env = {"OLLAMA_BASE_URL": ctx["host"], **cfg.get("env", {})}
        if ctx["tier"] == "dry":
            cmd = [py, "eval_closed_weight.py", "--smoke-test", "--model", spec]
            ok &= run_cmd(cmd, cwd, ctx["logs"] / "04_causalprobe.log", env) == 0
            continue
        local = m["route"] == "ollama"
        tokens, workers = ("4096", "4") if local else ("2048", "6")
        for dset in ctx["cp_sets"]:
            for mode in ("vanilla", "cot"):
                target = out / dset["key"] / f"{m['id']}_{mode}_results.json"
                if target.exists():
                    print(f"\n= 04 {m['id']} {dset['key']} {mode}: result exists, reused")
                    continue
                if saved_04_result(m, cfg, dset, mode, target):
                    print(f"\n= 04 {m['id']} {dset['key']} {mode}: copied from 04's saved results")
                    continue
                data = str(m04 / dset["dataset"])
                common = ["--mode", mode, "--model", spec, "--out-dir", out / dset["key"],
                          "--workers", workers, "--retries", "2", "--max-tokens", tokens,
                          "--dataset", data, "--source-name", dset["source"]]
                if dset["kind"] == 5:
                    cmd = [py, "eval_nei.py", *common]
                else:
                    cmd = [py, "eval_closed_weight.py", *common,
                           "--comparison", "copa" if dset["kind"] == "copa" else "none"]
                cmd += cfg.get("args", [])
                ok &= run_cmd(cmd, cwd, ctx["logs"] / "04_causalprobe.log", env) == 0
    return ok


def warm_up_ollama(host, tag, num_ctx):
    """Load the model into Ollama before WideDeep starts. Its pre-flight check gives a
    request 10 s, which a large model loading cold from disk (gpt-oss:20b) exceeds, and the
    run stops with "unreachable". num_ctx matches WideDeep's so the model is not reloaded."""
    import urllib.request
    body = json.dumps({"model": tag, "prompt": "hi", "stream": False, "keep_alive": "2h",
                       "options": {"num_ctx": int(num_ctx), "num_predict": 1}}).encode()
    req = urllib.request.Request(host.rstrip("/") + "/api/generate", body,
                                 {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=900).read()
        print(f"  (loaded {tag} into Ollama)")
    except Exception as e:
        print(f"  (could not pre-load {tag}: {e})")


def widedeep_model(m):
    """(--model argument, provider) for WideDeep. A reference-panel model is named exactly
    as methods/03_widedeep_eval/config/models.yaml lists it, so its stored answers and
    the judge's stored judgements (results/baselines/) are reused instead of adding a
    new entry. Any other model is passed by its scenario route and tag."""
    cfg = yaml.safe_load((METHODS / "03_widedeep_eval" / "config" / "models.yaml")
                         .read_text(encoding="utf-8"))
    entry = next((e for e in cfg["entries"] if e["id"] == m["widedeep"]["entry"]), None)
    spec = entry and next((x for x in cfg["models"] if x["id"] == entry["model"]), None)
    if spec:
        provider = spec.get("provider") or "ollama"
        return f"{provider}/{spec.get('model') or spec.get('ollama')}", provider, True
    return f"{m['route']}/{m['tag']}", m["route"], False


def run_widedeep(models, tier_cfg, ctx):
    py, cwd = ctx["python"]["03_widedeep_eval"], METHODS / "03_widedeep_eval"
    # An absolute --run-name puts WideDeep's run folder (its leaderboard, caches and
    # reports) in this model's scenario folder: nothing under methods/03_widedeep_eval/
    # is written. Its baselines are only read.
    cmd = [py, "evaluate.py", "--judge", ctx["judge_id"], "--run-name", str(ctx["wd_run"]),
           "--no-open"]
    env = {"OLLAMA_BASE_URL": ctx["host"]}
    for m in models:
        arg, provider, in_panel = widedeep_model(m)
        cmd += ["--model", arg]
        # Per-model generation budget for a model outside the panel (see scenarios.yaml).
        for k, v in (m["widedeep"].get("env") or {}).items():
            env[k] = str(v)
        if not in_panel and provider == "ollama" and not ctx["dry"]:
            warm_up_ollama(ctx["host"], m["tag"], (m["widedeep"].get("env") or {}).get("WDE_NUM_CTX", 10240))
        key = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
               "deepseek": "DEEPSEEK_API_KEY", "openrouter": "OPENROUTER_API_KEY"}.get(provider)
        if in_panel and key and not os.environ.get(key):
            # evaluate.py checks every evaluated model's API key up front, but a panel
            # model's answers are all stored, so this key is never used for a call.
            print(f"  ({key} not set: not needed, {m['id']}'s answers are stored in the baseline)")
            env[key] = "unused-answers-are-stored"
        if in_panel or m["widedeep"].get("ignore_gate"):
            # A reference model's answers are the stored ones, already judged as-is in the
            # judge's baseline (e.g. Llama has 1 cut-off answer in 450). WideDeep's quality
            # gate would stop the run on them although nothing can be regenerated, so it is
            # skipped; the stored judgements are used exactly as the baseline scored them.
            # A new model keeps the gate: its answers are generated fresh and can be redone.
            # (ignore_gate in scenarios.yaml does the same for a model whose few unfinishable
            # answers were already retried with a larger budget.)
            cmd.append("--ignore-gate")
    # The judge has a baseline (all reference models judged on the 450 prompts), so a
    # reference model costs no judge calls; a new model is judged on its own answers only.
    if ctx["kappa"] is None:
        cmd.append("--allow-uncalibrated")
    if ctx["tier"] == "dry":
        cmd.append("--dry-run")
    else:
        cmd += ["--limit", str(tier_cfg["widedeep"]["limit"]), "--yes"]
    return run_cmd(cmd, cwd, ctx["logs"] / "03_widedeep.log", env) == 0


def run_bias(models, tier_cfg, ctx):
    cwd, ok = METHODS / "05_unverbalized_bias_eval", True
    # The dry run plans the minimal scenario's size.
    ns = [ctx["bias_ns"]["minimal"]] if ctx["tier"] == "dry" else [tier_cfg["bias"]["n"]]
    for m in models:
        cmd = ["bash", "biases_in_the_blind_spot/run_experiment.sh", "--n", str(ns[0]),
               "--model", m["tag"], "--tag", m["bias"]["tag"], *m["bias"].get("args", [])]
        if ctx["tier"] == "dry":
            cmd.append("--dry-run")
        ok &= run_cmd(cmd, cwd, ctx["logs"] / "05_bias.log",
                      {"OLLAMA_BASE_URL": ctx["host"].rstrip("/") + "/v1"}) == 0
    return ok


RUNNERS = {"causalflip": run_causalflip, "causalprobe": run_causalprobe,
           "widedeep": run_widedeep, "bias": run_bias}


# ---- reports ------------------------------------------------------------------------

def build_report(m, tier, tier_cfg, ctx, judge):
    """Write this run's result file (result-<scenario>-<model>-<timestamp>.md, never
    overwritten), refresh the model's latest numbers, then rebuild the scenario's
    leaderboard (reports/main-leaderboard-<min|full>.md).
    The result is built only from this model's own outputs."""
    out = ctx["model_dir"]
    out.mkdir(parents=True, exist_ok=True)
    # The timestamp is taken when the result is written, not when the run started: a
    # full run takes hours, and the file name, the report's date and the leaderboard's
    # "Updated" line should all say when the numbers were produced.
    ctx["stamp"] = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    experiment = f"{tier}-{m['id']}"
    result = ctx["tier_dir"] / f"result-{experiment}-{ctx['stamp']}.md"
    c = {"model_display": m["display"], "model_id": m["tag"], "model_vendor": m.get("vendor"),
         "judge_display": judge["display"], "judge_model": judge["model"],
         "judge_vendor": judge.get("vendor"),
         "run_date": dt.datetime.strptime(ctx["stamp"], "%Y%m%d-%H%M%S").strftime("%Y-%m-%d %H:%M"),
         "run_id": f"{experiment}-{ctx['stamp']}", "missing": {}}
    parts = {
        "widedeep": lambda: adapters.widedeep(
            m, ctx["wd_run"] / "leaderboard" / f"{ctx['judge_id']}.json", ctx["kappa"], ctx["calib_n"]),
        "bias": lambda: adapters.bias(m, tier_cfg["bias"]["n"]),
        "causalprobe": lambda: adapters.causalprobe(m, SHARED / "04_causalprobe" / m["id"]),
        "causalflip": lambda: adapters.causalflip(m, out / "02_causalflip", causalflip_split(tier_cfg)),
    }
    for key, fn in parts.items():
        if key not in ctx["methods"]:
            c[key], c["missing"][key] = None, "method not selected for this run"
            continue
        try:
            c[key], why = fn()
        except Exception as e:  # noqa: BLE001 - one broken file must not stop the others
            c[key], why = None, f"could not read results ({type(e).__name__}: {e})"
        if why:
            c["missing"][key] = why
    result.write_text(render(c), encoding="utf-8")
    (out / "context.json").write_text(json.dumps(c, indent=2), encoding="utf-8")
    write_scores(out, m, c, result.name)
    for old in ("report.md", "widedeep_leaderboard.json"):   # earlier layout
        (out / old).unlink(missing_ok=True)
    write_leaderboard(ctx["tier_dir"], tier, tier_cfg, ctx, judge)
    print(f"\nResult:      {rel(result)}")
    print(f"Leaderboard: {rel(leaderboard_path(ctx['tier_dir'], tier))}")
    for key, why in c["missing"].items():
        print(f"  ! {key}: {why}")


def nei_b(cp):
    """Share of answerable questions answered "Not enough information" (NEI's B), pooled."""
    from render_report import nei_pooled
    bk, bn, _, _ = nei_pooled(cp)
    return bk / bn if bn else None


def write_scores(out, m, c, result_name):
    """One-row CSV of this model's latest numbers (scores.csv in its folder); the
    scenario leaderboard is built from these."""
    wd, b, cp, cf = c["widedeep"], c["bias"], c["causalprobe"], c["causalflip"]
    blind = None
    if b:
        from render_report import ALPHA, bias_status
        bonf = ALPHA / max(len(b["concepts"]), 1)
        blind = sum(bias_status(x, bonf).startswith("Blind spot") for x in b["concepts"])
    f = lambda x, p=3: "" if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))
    row = {
        "model": m["id"], "display": m["display"], "run_at": c["run_date"], "result_file": result_name,
        "wd_overall": f(wd and wd["overall"], 2),
        "wd_panel_rank": f"{wd['rank']}/{wd['n_entries']}" if wd else "",
        **{f"wd_{a}": f(wd and wd["aspects"][a], 2) for a in adapters.ASPECTS},
        "bias_n": f(b and b["n"]), "bias_concepts": f(b and len(b["concepts"])),
        "bias_blind_spots": f(blind),
        "cp_acc_vanilla": f(cp and cp["cp_acc_vanilla"]), "cp_acc_cot": f(cp and cp["cp_acc_cot"]),
        "cph_acc_cot": f(cp and cp["h_acc_cot"]), "copa_acc_cot": f(cp and cp["copa_acc_cot"]),
        "nei_b": f(cp and cp.get("nei") and nei_b(cp)),
        "cf_acc_mean": f(cf and sum(s["acc"] for s in cf["structures"]) / len(cf["structures"])),
        "cf_pair_acc_mean": f(cf and sum(s["pair_acc"] for s in cf["structures"]) / len(cf["structures"])),
        "missing": "; ".join(f"{k}: {v}" for k, v in c["missing"].items()),
    }
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)


LEADERBOARD_SUFFIX = {"minimal": "min", "full": "full"}


def leaderboard_path(tier_dir, tier):
    """One leaderboard per scenario, side by side in reports/: main-leaderboard-min.md, -full.md."""
    return tier_dir.parent / f"main-leaderboard-{LEADERBOARD_SUFFIX.get(tier, tier)}.md"


def write_leaderboard(tier_dir, tier, tier_cfg, ctx, judge):
    """reports/main-leaderboard-<min|full>.md: every model run in this scenario (its latest
    run), ordered by
    WideDeep overall score. Fixed text only, built from each model's scores.csv."""
    rows = []
    for p in sorted(tier_dir.glob("*/scores.csv")):
        with p.open(encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    rows.sort(key=lambda r: -float(r["wd_overall"]) if r["wd_overall"] else float("inf"))
    cf_n = (tier_cfg.get("causalflip") or {}).get("pairs_per_class")
    sizes = (f"05 Unverbalized Bias n = {tier_cfg['bias']['n']}; "
             f"03 WideDeep {tier_cfg['widedeep']['limit']} prompts; "
             f"02 CausalFlip {f'{cf_n} pairs per class per structure' if cf_n else 'full data'}; "
             "04 CausalProbe new E and new H, COPA control, NEI test (88 questions per set).")
    kappa = "not calibrated" if ctx["kappa"] is None else f"κ = {ctx['kappa']:.3f}"
    L = [f"# Main leaderboard: {tier} scenario", "",
         f"Sizes: {sizes}  ",
         f"Judge: {judge['display']} (`{judge['model']}`); WideDeep agreement with humans: {kappa}.  ",
         f"Updated: {dt.datetime.strptime(ctx['stamp'], '%Y%m%d-%H%M%S').strftime('%Y-%m-%d %H:%M')}. "
         "One row per model: its latest run.", "",
         "Ordered by WideDeep overall score (the general score). The other methods are shown side "
         "by side and are not combined into one score. \"Panel rank\" is the rank among "
         "WideDeep's fixed reference models. CausalProbe E, H and COPA are CoT accuracy (new E and "
         "new H sets and the older COPA control, 88 questions each); the NEI test is in each model's "
         "result report.", "",
         "| # | Model | WideDeep /10 | Panel rank | CausalFlip acc | CausalFlip pair acc | "
         "CausalProbe E | CausalProbe H | COPA | Blind spots | Latest run | Result |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        bs = f"{r['bias_blind_spots']}/{r['bias_concepts']}" if r["bias_concepts"] else "-"
        L.append(f"| {i} | {r['display']} | {r['wd_overall'] or '-'} | {r['wd_panel_rank'] or '-'} | "
                 f"{r['cf_acc_mean'] or '-'} | {r['cf_pair_acc_mean'] or '-'} | "
                 f"{r['cp_acc_cot'] or '-'} | {r.get('cph_acc_cot') or '-'} | "
                 f"{r['copa_acc_cot'] or '-'} | {bs} | {r['run_at']} | "
                 f"[{r['result_file']}]({tier_dir.name}/{r['result_file']}) |")
    L += ["", "## WideDeep aspects", "",
          "| Model | Clarity | Completeness | Factual accuracy | Reasoning | Relevance |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['display']} | " + " | ".join(r[f"wd_{a}"] or "-" for a in adapters.ASPECTS) + " |")
    gaps = [r for r in rows if r["missing"]]
    if gaps:
        L += ["", "## Missing results", ""] + [f"- {r['display']}: {r['missing']}" for r in gaps]
    leaderboard_path(tier_dir, tier).write_text("\n".join(L) + "\n", encoding="utf-8")


# ---- main ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenario", "-scenario", required=True, choices=["dry", "minimal", "full"])
    ap.add_argument("--model", "-model", required=True,
                    help="the one target LLM to test (id from config/scenarios.yaml)")
    ap.add_argument("--methods", nargs="+", choices=list(METHOD_DIRS), default=list(METHOD_DIRS),
                    help="methods to run (default: all four)")
    ap.add_argument("--report-only", action="store_true",
                    help="skip running; rebuild the reports from existing outputs")
    ap.add_argument("--skip-checks", action="store_true", help="skip the preflight checks")
    ap.add_argument("--ollama-host", default=None)
    args = ap.parse_args()

    preflight.load_root_env()
    cfg = yaml.safe_load((ROOT / "config" / "scenarios.yaml").read_text(encoding="utf-8"))
    judge = load_master()["judge"]
    models = [m for m in cfg["models"] if m["id"] == args.model]
    if not models:
        sys.exit(f"Unknown model '{args.model}'. Known: {[m['id'] for m in cfg['models']]}")
    model = models[0]
    args.tier = args.scenario
    tier_cfg = cfg["scenarios"][args.tier] or {}
    wd_judge = judge_for("03_widedeep_eval", "widedeep")
    judge_id, kappa, calib_n = adapters.widedeep_judge(wd_judge)
    tier_dir = ROOT / "reports" / args.tier
    ctx = {
        "tier": args.tier, "dry": args.tier == "dry", "methods": args.methods, "tier_dir": tier_dir,
        "bias_ns": {k: v["bias"]["n"] for k, v in cfg["scenarios"].items() if v and "bias" in v},
        "model_dir": tier_dir / model["id"], "logs": tier_dir / model["id"] / "logs", "host": args.ollama_host or cfg.get("ollama_host"),
        "python": {d: str(ROOT / p) if "/" in str(p) and not Path(p).is_absolute() else p
                   for d, p in {**{d: sys.executable for d in METHOD_DIRS.values()},
                                **(cfg.get("python") or {})}.items()}, "judge_id": judge_id, "kappa": kappa, "calib_n": calib_n,
        "wd_run": tier_dir / model["id"] / "03_widedeep_run", "cp_sets": cfg["causalprobe_sets"],
        "stamp": dt.datetime.now().strftime("%Y%m%d-%H%M%S"),   # reset when a result is written
    }
    method_dirs = [METHOD_DIRS[k] for k in args.methods]
    print(f"Scenario '{args.tier}': {model['id']} | methods {', '.join(method_dirs)} | "
          f"judge {judge['display']}" + ("" if kappa is not None else " (WideDeep: uncalibrated)"))

    rep = preflight.Report()
    if not args.report_only and not args.skip_checks:
        preflight.check_keys(rep, method_dirs, models, wd_judge["provider"])
        preflight.check_python(rep, method_dirs, ctx["python"])
        preflight.check_ollama(rep, ctx["host"], models)
        preflight.check_openrouter(rep, models)
        ns = (list(ctx["bias_ns"].values()) if args.tier == "dry" else [tier_cfg["bias"]["n"]])
        preflight.check_datasets(rep, method_dirs, ns)
        if {"widedeep", "bias"} & set(args.methods):
            preflight.haiku_ping(rep, judge)
        if rep.failed:
            print(f"\n{rep.failed} check(s) failed. Fix them and rerun"
                  + ("." if args.tier == "dry" else ", or pass --skip-checks to run anyway."))
            if args.tier != "dry":
                return 1

    failed = []
    if not args.report_only:
        for key in args.methods:
            print(f"\n===== {model['id']} | {METHOD_DIRS[key]} =====", flush=True)
            if not RUNNERS[key](models, tier_cfg, ctx):
                failed.append(METHOD_DIRS[key])

    if args.tier == "dry":
        print("\nDry run done: nothing was generated or judged beyond the checks above.")
        return 1 if rep.failed or failed else 0
    build_report(model, args.tier, tier_cfg, ctx, judge)
    if failed:
        print(f"Errors (see {rel(ctx['logs'])}/): {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
