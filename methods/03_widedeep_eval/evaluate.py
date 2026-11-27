#!/usr/bin/env python3
"""
Evaluate a model in one line -- no calibration, no config editing.

    python evaluate.py --model openai/gpt-5.4-nano
    python evaluate.py --model ollama/llama3.1:8b --judge gemma4-e4b
    python evaluate.py --model gemini/gemini-3.5-flash-lite --model openai/gpt-5.4-nano

The model is written provider/model-id. Providers: openai, gemini, deepseek,
openrouter (API key needed), ollama, vllm (local server). The judge is an id from
config/judges.yaml; default is the registry's default (GPT 5.6 Luna).

What happens: check the dataset, API keys and that every model answers -> show
the plan and ask to continue -> generate 450 answers -> judge them -> rank against
the reference panel -> write results/run-<model>/<model>/report.md and report.html
and open the HTML. Rerunning the same line resumes; nothing finished is redone.
"""
from __future__ import annotations

import argparse
import getpass
import os
import sys
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Every path below (config/, data/, results/) is relative to this folder, so the
# command works no matter where it is run from.
os.chdir(HERE)
sys.path.insert(0, str(HERE))

try:
    from dotenv import load_dotenv
    load_dotenv(HERE / ".env")
except ImportError:
    pass

DATA = Path("data/LLMEval2_benchmark.json")


def _ask(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return ""


def _interactive() -> bool:
    # Both ends must be a terminal. stdin alone is not enough on Windows, where
    # NUL reports isatty() -- and getpass reads the console directly, so a
    # scripted run would hang on a prompt nobody can see.
    return sys.stdin.isatty() and sys.stdout.isatty()


def check_dataset() -> bool:
    if DATA.exists():
        print(f"✓ Dataset found ({DATA})")
        return True
    print(f"✗ Dataset missing: {HERE / DATA}")
    print("  Download LLMEval2_benchmark.json.zip from the link in the WideDeep README")
    print("  (https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/WideDeep),")
    print(f"  unzip it, and put LLMEval2_benchmark.json in {HERE / 'data'}")
    return False


def check_keys(providers: set) -> bool:
    """Every API provider in use needs its key; ask for a missing one and offer to save it."""
    from wde.run import API_KEY_ENV
    ok = True
    for provider in sorted(providers):
        env = API_KEY_ENV.get(provider)
        if not env:
            continue  # local server (ollama / vllm) or mock: no key
        if os.environ.get(env):
            print(f"✓ {env} found")
            continue
        if not _interactive():
            print(f"✗ {env} is not set. Add a line  {env}=your-key  to {HERE / '.env'}")
            ok = False
            continue
        key = getpass.getpass(f"  {env} is not set. Paste your {provider} API key "
                              f"(input hidden): ").strip()
        if not key:
            print(f"✗ No key given for {provider}.")
            ok = False
            continue
        os.environ[env] = key
        if _ask(f"  Save it to {HERE / '.env'} for next time? [y/N] ").strip().lower() == "y":
            with (HERE / ".env").open("a", encoding="utf-8") as fh:
                fh.write(f"\n{env}={key}\n")
            print("  Saved (.env is never committed).")
        print(f"✓ {env} set")
    return ok


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(
        prog="evaluate.py",
        description="Evaluate one or more models against the reference panel and write a report.",
    )
    p.add_argument("--model", action="append", required=True, metavar="PROVIDER/MODEL",
                   help="model to evaluate, e.g. openai/gpt-5.4-nano or ollama/llama3.1:8b "
                        "(repeat to evaluate several)")
    p.add_argument("--judge", action="append", default=None, metavar="JUDGE",
                   help="judge id from config/judges.yaml (default: the registry default); "
                        "repeat for several judges")
    p.add_argument("--yes", action="store_true", help="do not ask before starting")
    p.add_argument("--no-open", action="store_true", help="do not open the report in a browser")
    p.add_argument("--dry-run", action="store_true", help="show the plan, spend nothing")
    p.add_argument("--allow-uncalibrated", action="store_true",
                   help="allow a judge written provider/model that has no calibration")
    p.add_argument("--ignore-gate", action="store_true",
                   help="judge even when some answers are empty or cut off (same as cli.py run "
                        "--ignore-gate): empty answers are skipped, cut-off ones judged as-is")
    # Advanced; defaults match how the reference panel was built.
    p.add_argument("--limit", type=int, default=450, help=argparse.SUPPRESS)
    p.add_argument("--seed", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--workers", type=int, default=4, help=argparse.SUPPRESS)
    p.add_argument("--judge-workers", type=int, default=8, help=argparse.SUPPRESS)
    p.add_argument("--base-url", default=None, help=argparse.SUPPRESS)
    p.add_argument("--run-name", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    from wde.data import load_llmeval2, subsample
    from wde.judges import load_registry, resolve_judges
    from wde.models import load_config, model_from_cli
    from wde.run import log_to, run_name_for, run_pipeline

    models, entries, gen = load_config("config/models.yaml")
    registry, default_id = load_registry("config/judges.yaml")
    try:
        judges = resolve_judges(",".join(args.judge) if args.judge else None, registry,
                                default_id, allow_uncalibrated=args.allow_uncalibrated)
        added = [model_from_cli(m, models, entries) for m in args.model]
    except ValueError as e:
        print(f"✗ {e}")
        return 2

    evaluated = []
    for spec, spec_entries in added:
        if spec.id not in {m.id for m in models}:
            models.append(spec)
            entries.extend(spec_entries)
        if spec.id not in evaluated:
            evaluated.append(spec.id)
    by_id = {m.id: m for m in models}

    print("Checking setup...")
    providers = {by_id[m].provider or "ollama" for m in evaluated} | {j.provider for j in judges}
    if not (check_dataset() & check_keys(providers)):
        print("\nFix the item(s) marked ✗ above, then rerun the same command.")
        return 1
    print()

    samples = subsample(load_llmeval2(str(DATA)), n=args.limit, seed=args.seed,
                        stratify_by_dataset=True, exclude_ties=False)
    run_dir = Path("results") / (args.run_name or run_name_for(evaluated))

    def confirm(plan: str) -> bool:
        if args.yes or not _interactive():
            return True
        return _ask("\nContinue? [y/N] ").strip().lower() == "y"

    with log_to(run_dir / "run.log"):
        code, reports = run_pipeline(
            models=models, entries=entries, gen=gen, evaluated_models=evaluated,
            judges=judges, registry=registry, samples=samples, run_dir=run_dir,
            seed=args.seed, base_url=args.base_url, workers=args.workers,
            judge_workers=args.judge_workers, dry_run=args.dry_run, confirm=confirm,
            ignore_gate=args.ignore_gate,
        )
    if code == 0 and reports:
        print("\nDone.")
        for r in reports:
            print(f"  {r.resolve()}")
        if not args.no_open:
            for r in reports:
                webbrowser.open(r.resolve().as_uri())
    elif code == 1 and not args.dry_run:
        print(f"\nStopped. Details are in {run_dir / 'run.log'}. "
              f"Rerun the same command to continue.")
    return code


if __name__ == "__main__":
    sys.exit(main())
