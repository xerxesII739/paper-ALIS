#!/usr/bin/env python3
"""
WideDeep-Eval CLI.

    python cli.py selftest                      # offline, no API key, no data
    python cli.py inspect  --data data/LLMEval2_benchmark.json
    python cli.py calibrate --data data/LLMEval2_benchmark.json --limit 150
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Load .env if python-dotenv is installed (optional convenience).
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from wde.aspects import DEFAULT_TAXONOMY, resolve_taxonomy
from wde.calibrate import run_calibration
from wde.data import inspect_dataset, load_llmeval2, make_synthetic_dataset, subsample
from wde.judge import JudgeConfig, calls_per_response
from wde.providers import build_judge_client
from wde.report import write_report


def cmd_inspect(args) -> int:
    samples = load_llmeval2(args.data)
    info = inspect_dataset(samples)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print()
    if info["matches_paper_counts"]:
        print("OK: label counts match the WideDeep paper exactly (1050 / 1021 / 482 of 2553).")
        print("    The `human` field decoding is confirmed correct.")
    else:
        print("WARNING: decoded label counts do NOT match the paper's stated")
        print(f"         {info['expected_counts_from_paper']} out of {info['expected_total_from_paper']}.")
        print("         Check `raw_human_values` above and adjust parse_human_label() in wde/data.py")
        print("         before running calibration -- otherwise the agreement numbers are meaningless.")
    if info["unknown_labels"]:
        print(f"WARNING: {info['unknown_labels']} samples had an undecodable `human` field.")
    if info["unmapped_task_families"]:
        print(f"NOTE: task families with no prompt framing (will fall back to QA): "
              f"{info['unmapped_task_families']}")
    return 0 if info["matches_paper_counts"] else 1


def _build_cfg(args) -> JudgeConfig:
    aspects = resolve_taxonomy(args.aspects.split(",") if args.aspects else None)
    return JudgeConfig(
        aspects=aspects,
        n_layers=args.layers,
        window_size=args.window,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        parse_retries=args.parse_retries,
        keep_content=not args.no_content,
        think=getattr(args, "think", None),
        num_ctx=getattr(args, "num_ctx", None),
    )


def cmd_calibrate(args) -> int:
    cfg = _build_cfg(args)

    if args.synthetic:
        samples = make_synthetic_dataset(n=args.limit or 24, seed=args.seed)
        print(f"Using {len(samples)} SYNTHETIC samples (no real data).")
    else:
        all_samples = load_llmeval2(args.data)
        info = inspect_dataset(all_samples)
        if not info["matches_paper_counts"] and not args.force:
            print("Refusing to calibrate: decoded label counts do not match the paper's.")
            print("Run `python cli.py inspect --data ...` to see what was decoded.")
            print("Pass --force to proceed anyway (agreement numbers will be unreliable).")
            return 1
        samples = subsample(
            all_samples, n=args.limit, seed=args.seed,
            stratify_by_dataset=True, exclude_ties=args.exclude_ties,
        )
        print(f"Loaded {len(all_samples)} samples; calibrating on {len(samples)}.")

    client = build_judge_client(
        model=args.model, provider=args.provider,
        base_url=args.base_url,
    )

    est = len(samples) * 2 * calls_per_response(cfg)
    print(f"Judge: {args.provider}/{args.model} | aspects={len(cfg.aspects)} "
          f"layers={cfg.n_layers} | up to {est:,} calls")

    if args.dry_run:
        print("Dry run — stopping before any API calls.")
        return 0

    out_dir = Path(args.out) / args.run_name
    res = run_calibration(
        client=client, samples=samples, cfg=cfg,
        out_dir=out_dir, workers=args.workers,
    )
    md_path = write_report(res, judge_model=args.model, run_name=args.run_name, out_dir=out_dir)

    print()
    print(md_path.read_text(encoding="utf-8"))
    print(f"\nWritten to: {md_path}")
    return 0


def cmd_selftest(args) -> int:
    """End-to-end run with a mock judge and synthetic data. No API key, no spend."""
    print("=== WideDeep-Eval selftest (offline, mock judge) ===\n")

    samples = make_synthetic_dataset(n=args.limit, seed=0)
    info = inspect_dataset(samples)
    print(f"Synthetic dataset: {info['n_samples']} samples, "
          f"labels={info['label_counts']}, families={len(info['dataset_counts'])}\n")

    cfg = JudgeConfig(aspects=DEFAULT_TAXONOMY, n_layers=2)
    client = build_judge_client(model="mock", provider="mock")

    out_dir = Path(args.out) / "selftest"
    # Start clean so repeated selftests are not served from cache.
    cache = out_dir / "judgements.jsonl"
    if cache.exists():
        cache.unlink()

    res = run_calibration(client=client, samples=samples, cfg=cfg,
                          out_dir=out_dir, workers=4)
    md_path = write_report(res, judge_model="mock", run_name="selftest", out_dir=out_dir)

    print()
    print(md_path.read_text(encoding="utf-8"))

    checks = {
        "all samples judged": res.n_evaluated == len(samples),
        "scores were parsed": res.score_distribution.get("n_scores", 0) > 0,
        "no parse failures": res.parse_failure_rate == 0.0,
        "kappa is computable": res.kappa == res.kappa,  # not NaN
        "both layers recorded": len(res.layer_comparison) == 2,
        "per-aspect breakdown": len(res.per_aspect) == len(DEFAULT_TAXONOMY),
        "report written": md_path.exists(),
    }
    print("\n=== Selftest checks ===")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    failed = [k for k, v in checks.items() if not v]
    if failed:
        print(f"\nSELFTEST FAILED: {failed}")
        return 1
    print("\nSELFTEST PASSED — pipeline works end to end.")
    print("The mock judge scores by response length, so the kappa above is a")
    print("plumbing check, not a quality measure.")
    return 0



def cmd_diagnose(args) -> int:
    """Post-mortem on a finished run's raw judge replies, to explain parse failures."""
    import json as _json
    from collections import Counter

    path = Path(args.out) / args.run_name / "judgements.jsonl"
    if not path.exists():
        print(f"No cache found at {path}")
        return 1

    total = 0
    failed = 0
    truncated_flag = 0
    looks_truncated = 0
    no_score_token = 0
    lengths = []
    examples = []

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = _json.loads(line)
        for n in rec.get("neurons", []):
            total += 1
            content = n.get("content", "") or ""
            lengths.append(len(content))
            if n.get("truncated"):
                truncated_flag += 1
            if n.get("score") is None:
                failed += 1
                # Heuristics for runs recorded before finish_reason was tracked.
                if "score" not in content.lower():
                    no_score_token += 1
                if content and content.rstrip()[-1:] not in ".!?\"')]}":
                    looks_truncated += 1
                if len(examples) < args.examples:
                    examples.append((n.get("aspect"), n.get("layer"), content))

    print(f"Run: {args.run_name}")
    print(f"  neuron calls recorded : {total}")
    print(f"  unparseable scores    : {failed} ({failed/total:.1%})" if total else "  no calls")
    print(f"  flagged truncated     : {truncated_flag}")
    if failed:
        print(f"  of the failures:")
        print(f"    no 'score' token anywhere : {no_score_token} ({no_score_token/failed:.0%})")
        print(f"    ends mid-sentence         : {looks_truncated} ({looks_truncated/failed:.0%})")
    if lengths:
        lengths.sort()
        print(f"  reply length chars: min={lengths[0]} median={lengths[len(lengths)//2]} max={lengths[-1]}")

    print()
    if failed and looks_truncated / max(failed, 1) > 0.5:
        print("DIAGNOSIS: most failures end mid-sentence -> the judge is being cut off by")
        print("           max_tokens before it reaches the score line.")
        print("           Fix: raise --max-tokens (try 1024) and/or shorten the requested evidence.")
    elif failed and no_score_token / max(failed, 1) > 0.5:
        print("DIAGNOSIS: the judge is completing but ignoring the output format.")
        print("           Fix: raise --parse-retries, or widen the parser in wde/judge.py.")
    elif failed:
        print("DIAGNOSIS: mixed causes -- inspect the examples below.")
    else:
        print("No parse failures. Nothing to diagnose.")

    for aspect, layer, content in examples:
        print()
        print(f"--- failed reply (aspect={aspect}, layer={layer}), last 300 chars ---")
        print(content[-300:] if content else "(empty)")
    return 0



def _gen_client(model_tag, provider, base_url):
    from wde.run import gen_client
    return gen_client(model_tag, provider, base_url)


def cmd_check_models(args) -> int:
    """Verify every model tag is reachable BEFORE starting a long, billed GPU run."""
    from wde.models import load_config, models_used_by

    models, entries, gen = load_config(args.config)
    by_id = {m.id: m for m in models}
    needed = models_used_by(entries)
    if getattr(args, "models", None):
        want = set(args.models.split(","))
        unknown = want - set(by_id)
        if unknown:
            print(f"Unknown model id(s): {sorted(unknown)}. Known: {sorted(by_id)}")
            return 1
        needed = [m for m in needed if m in want]
        entries = [e for e in entries if e.model in want]

    print(f"Config: {args.config}")
    print(f"  {len(models)} models, {len(entries)} leaderboard entries")
    print(f"  decoding (identical for all): {gen.as_dict()}\n")

    print("Leaderboard entries:")
    for e in entries:
        m = by_id[e.model]
        print(f"  {e.display:38} <- {m.provider_for(args.provider)}/{m.tag:22} field={e.field}")
    print()

    if args.no_probe:
        print("Skipping the live probe (--no-probe).")
        return 0

    bad = probe_models([by_id[m] for m in needed], args.provider, args.base_url)
    if bad:
        print(f"\n{len(bad)} model(s) unreachable. Fix these before running generate,")
        print("or the run will die partway through and you will pay for the GPU anyway.")
        return 1
    print("\nAll models reachable. Safe to run generate.")
    return 0


def probe_models(specs, default_provider, base_url) -> list:
    """Short probe per model on its own provider. Returns the tags that failed."""
    from wde.run import probe
    print(f"Probing with a short request per model (default provider: {default_provider})...")
    targets = [(m.tag, m.provider_for(default_provider), m.tag) for m in specs]
    return probe(targets, base_url, default_provider)


def cmd_generate(args) -> int:
    from wde.models import load_config, models_used_by
    from wde.generate import (generate_for_model, load_responses,
                              validate_generations, render_validation)

    models, entries, gen = load_config(args.config)
    by_id = {m.id: m for m in models}
    needed = models_used_by(entries)
    if getattr(args, "models", None):
        want = set(args.models.split(","))
        unknown = want - set(by_id)
        if unknown:
            print(f"Unknown model id(s): {sorted(unknown)}. Known: {sorted(by_id)}")
            return 1
        needed = [m for m in needed if m in want]
        entries = [e for e in entries if e.model in want]

    all_samples = load_llmeval2(args.data)
    samples = subsample(all_samples, n=args.limit, seed=args.seed,
                        stratify_by_dataset=True, exclude_ties=False)
    print(f"Loaded {len(all_samples)} samples; generating on {len(samples)} prompts.")
    print(f"Models: {', '.join(needed)}")
    print(f"Decoding (identical for all models): {gen.as_dict()}")

    out_path = Path(args.out) / args.run_name / "responses.jsonl"
    existing = load_responses(out_path)
    todo = sum(1 for m in needed for s in samples
               if f"{m}|{s.sample_id}" not in existing)
    print(f"Total generations: {len(needed)*len(samples)}  "
          f"({todo} to run, {len(needed)*len(samples)-todo} cached)\n")

    if args.dry_run:
        print("Dry run -- stopping before any generation.")
        return 0

    all_recs = []
    for mid in needed:
        spec = by_id[mid]
        provider = spec.provider_for(args.provider)
        url = args.base_url if provider == args.provider else None
        client = _gen_client(spec.tag, provider, url)
        recs = generate_for_model(
            client=client, spec=spec, samples=samples, cfg=gen,
            out_path=out_path, workers=args.workers, existing=existing,
        )
        all_recs.extend(recs)

    print()
    report = validate_generations(all_recs, by_id)
    print(render_validation(report))
    print(f"\nWritten to: {out_path}")
    print("\nNext: copy responses.jsonl off the pod, then SHUT THE POD DOWN.")
    print("Judging needs no GPU.")
    return 0 if report["ok"] else 1


def cmd_gen_report(args) -> int:
    """Re-check an existing responses.jsonl without regenerating."""
    from wde.models import load_config
    from wde.generate import load_responses, validate_generations, render_validation

    models, _, _ = load_config(args.config)
    by_id = {m.id: m for m in models}
    path = Path(args.out) / args.run_name / "responses.jsonl"
    recs = list(load_responses(path).values())
    if not recs:
        print(f"No generations found at {path}")
        return 1
    print(render_validation(validate_generations(recs, by_id)))
    return 0



def _judge_client_from(args):
    """Build the judge client from the --judge-* flags (independent of generation)."""
    from wde.providers import build_judge_client
    return build_judge_client(
        model=args.judge_model,
        provider=args.judge_provider,
        base_url=args.judge_base_url,
        # Some ollama model architectures (observed: qwen35) process requests
        # serially regardless of --workers, so a request can sit queued behind
        # several others -- the client's default 300s budget covers only the
        # request's own generation time, not that queueing wait. Same reasoning
        # as _gen_client's timeout bump.
        timeout=900.0,
    )


def cmd_judge_responses(args) -> int:
    from wde.models import load_config
    from wde.generate import load_responses
    from wde.judge_responses import judge_entries

    models, entries, _ = load_config(args.config)
    if args.entries:
        want = set(args.entries.split(","))
        entries = [e for e in entries if e.id in want]
        if not entries:
            print(f"No entries matched {sorted(want)}")
            return 1

    resp_path = Path(args.out) / args.run_name / "responses.jsonl"
    responses = load_responses(resp_path)
    if not responses:
        print(f"No generations found at {resp_path}. Run `generate` first.")
        return 1

    cfg = _build_cfg(args)
    client = _judge_client_from(args)
    print(f"Judge: {args.judge_provider}/{args.judge_model} | "
          f"aspects={len(cfg.aspects)} layers={cfg.n_layers}")

    if args.dry_run:
        n = sum(1 for e in entries for r in responses.values() if r.model_id == e.model)
        print(f"Would judge {n} (entry, prompt) pairs "
              f"~ {n*len(cfg.aspects)*cfg.n_layers:,} calls")
        print("Dry run -- stopping before any API calls.")
        return 0

    out_path = Path(args.out) / args.run_name / "entry_judgements.jsonl"
    judge_entries(client=client, entries=entries, responses=responses,
                  cfg=cfg, out_path=out_path, workers=args.workers)
    print(f"\nWritten to: {out_path}")
    print(f"Estimated spend: ${client.usage.summary().get('estimated_cost_usd', 0):.3f}")
    print("\nNext: python cli.py leaderboard --run-name " + args.run_name)
    return 0


def cmd_leaderboard(args) -> int:
    from wde.models import load_config
    from wde.judge_responses import load_judgements
    from wde.leaderboard import (aggregate, load_family_reliability, write_leaderboard)

    models, entries, _ = load_config(args.config)
    by_model = {m.id: m for m in models}
    meta = {
        e.id: {
            "display": e.display, "model": e.model, "field": e.field,
            "params_b": by_model[e.model].params_b,
            "released": by_model[e.model].released,
        }
        for e in entries
    }

    path = Path(args.out) / args.run_name / "entry_judgements.jsonl"
    judgements = list(load_judgements(path).values())
    if not judgements:
        print(f"No judgements at {path}. Run `judge-responses` first.")
        return 1

    reliability = load_family_reliability(args.calibration)
    if not reliability:
        print(f"[note] no calibration file at {args.calibration}; scoring on ALL families")
        print("       and reliability flags will be unavailable.")

    results, diag = aggregate(
        judgements, meta, reliability,
        reliable_only=not args.all_families, seed=args.seed,
    )
    out_dir = Path(args.out) / args.run_name
    p = write_leaderboard(results, diag, args.judge_model, out_dir,
                          calibrated_judge=args.calibrated_judge)
    print()
    print(p.read_text(encoding="utf-8"))
    print(f"\nWritten to: {p}")
    return 0


def cmd_run(args) -> int:
    """Config-driven twin of evaluate.py: models to evaluate are the ones in
    config/models.yaml that no shipped baseline has."""
    from wde.generate import load_responses
    from wde.judges import load_registry, resolve_judges
    from wde.models import load_config
    from wde.run import log_to, run_name_for, run_pipeline

    models, entries, gen = load_config(args.config)
    if args.entries:
        want = set(args.entries.split(","))
        unknown = want - {e.id for e in entries}
        if unknown:
            print(f"Unknown entry id(s): {sorted(unknown)}. Known: {sorted(e.id for e in entries)}")
            return 1
        entries = [e for e in entries if e.id in want]

    registry, default_id = load_registry(args.judges_config)
    judges = resolve_judges(args.judges, registry, default_id,
                            allow_uncalibrated=args.allow_uncalibrated)
    samples = subsample(load_llmeval2(args.data), n=args.limit, seed=args.seed,
                        stratify_by_dataset=True, exclude_ties=False)

    baseline_models = set()
    for j in list(judges) + registry:
        if j.baseline:
            baseline_models |= {r.model_id for r in
                                load_responses(Path(j.baseline) / "responses.jsonl").values()}
    evaluated = sorted({e.model for e in entries if e.model not in baseline_models})
    run_dir = Path(args.out) / (args.run_name or run_name_for(evaluated))

    with log_to(run_dir / "run.log"):
        code, _ = run_pipeline(
            models=models, entries=entries, gen=gen, evaluated_models=evaluated,
            judges=judges, registry=registry, samples=samples, run_dir=run_dir,
            seed=args.seed, default_provider=args.provider, base_url=args.base_url,
            workers=args.workers, judge_workers=args.judge_workers,
            max_tokens=args.max_tokens, reliable_only=args.reliable_only,
            ignore_gate=args.ignore_gate, dry_run=args.dry_run,
        )
    return code


def main() -> int:
    # Reports contain ★ / ⚠ / κ; the Windows console default codepage cannot
    # print them and would abort the run after all the work is done.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(prog="wde", description="WideDeep-Eval")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_judge_args(sp):
        sp.add_argument("--model", default="deepseek-v4-flash", help="judge model id")
        sp.add_argument("--provider", default="deepseek",
                        choices=["deepseek", "openai", "openrouter", "ollama", "vllm", "gemini", "anthropic", "mock"])
        sp.add_argument("--base-url", default=None, help="override the provider's base URL")
        sp.add_argument("--aspects", default=None,
                        help="comma-separated aspect keys (default: all five)")
        sp.add_argument("--layers", type=int, default=2, help="network depth")
        sp.add_argument("--window", type=int, default=2, help="neighbour window in deep layers")
        sp.add_argument("--temperature", type=float, default=0.0)
        sp.add_argument("--max-tokens", type=int, default=8192,
                        help="cap on judge reply length; too low truncates before the score "
                             "line, but raising it also makes this judge write longer replies")
        sp.add_argument("--parse-retries", type=int, default=2,
                        help="retries with a stricter format reminder when a score will not parse")
        sp.add_argument("--workers", type=int, default=8, help="concurrent judging units")
        sp.add_argument("--no-content", action="store_true",
                        help="do not store judge explanations (smaller cache)")
        sp.add_argument("--think", dest="think", action="store_true", default=None,
                        help="ask the judge to reason before scoring (only ollama's native "
                             "API honours this -- see OllamaNativeClient)")
        sp.add_argument("--no-think", dest="think", action="store_false",
                        help="suppress judge reasoning -- needed for models that think by "
                             "default and can burn the whole max-tokens budget on it")

    sp = sub.add_parser("inspect", help="check the dataset and its label decoding")
    sp.add_argument("--data", required=True)
    sp.set_defaults(func=cmd_inspect)

    sp = sub.add_parser("calibrate", help="calibrate the judge against human labels")
    sp.add_argument("--data", default="data/LLMEval2_benchmark.json")
    sp.add_argument("--limit", type=int, default=150, help="samples to calibrate on")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", default="results")
    sp.add_argument("--run-name", default="calibration")
    sp.add_argument("--exclude-ties", action="store_true",
                    help="drop human-tie samples (easier task, less realistic)")
    sp.add_argument("--synthetic", action="store_true", help="use synthetic data instead of a file")
    sp.add_argument("--dry-run", action="store_true", help="print the plan, make no API calls")
    sp.add_argument("--force", action="store_true", help="proceed despite a label-decoding mismatch")
    add_judge_args(sp)
    sp.set_defaults(func=cmd_calibrate)

    sp = sub.add_parser("diagnose", help="explain parse failures in a finished run")
    sp.add_argument("--run-name", default="calibration")
    sp.add_argument("--out", default="results")
    sp.add_argument("--examples", type=int, default=2, help="failed replies to print")
    sp.set_defaults(func=cmd_diagnose)

    def add_gen_args(sp):
        sp.add_argument("--config", default="config/models.yaml")
        sp.add_argument("--provider", default="ollama",
                        choices=["ollama", "vllm", "openai", "openrouter", "deepseek", "gemini", "mock"])
        sp.add_argument("--base-url", default=None,
                        help="e.g. http://localhost:11434/v1 for Ollama")
        sp.add_argument("--models", default=None,
                        help="comma-separated model ids to include (default: all in config)")

    sp = sub.add_parser("check-models", help="verify model tags before a billed GPU run")
    add_gen_args(sp)
    sp.add_argument("--no-probe", action="store_true", help="show config only, no live calls")
    sp.set_defaults(func=cmd_check_models)

    sp = sub.add_parser("generate", help="Phase 2 stage 1: generate model responses")
    add_gen_args(sp)
    sp.add_argument("--data", default="data/LLMEval2_benchmark.json")
    sp.add_argument("--limit", type=int, default=150)
    sp.add_argument("--seed", type=int, default=0,
                    help="must match the calibration seed to reuse its reliability numbers")
    sp.add_argument("--out", default="results")
    sp.add_argument("--run-name", default="phase2")
    sp.add_argument("--workers", type=int, default=4,
                    help="concurrent requests; needs OLLAMA_NUM_PARALLEL set on the server")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_generate)

    sp = sub.add_parser("gen-report", help="re-check an existing responses.jsonl")
    add_gen_args(sp)
    sp.add_argument("--out", default="results")
    sp.add_argument("--run-name", default="phase2")
    sp.set_defaults(func=cmd_gen_report)

    def add_judge_model_args(sp):
        """Judge model selection, independent of the generation model."""
        sp.add_argument("--judge-model", default="deepseek-v4-flash",
                        help="model used AS THE JUDGE")
        sp.add_argument("--judge-provider", default="deepseek",
                        choices=["deepseek", "openai", "openrouter", "ollama", "vllm", "gemini", "anthropic", "mock"],
                        help="where the judge runs (use ollama/vllm to judge on the pod)")
        sp.add_argument("--judge-base-url", default=None)
        sp.add_argument("--calibrated-judge", default="deepseek-v4-flash",
                        help="judge validated in Phase 1; a mismatch triggers a warning")

    sp = sub.add_parser("judge-responses",
                        help="Phase 2 stage 2: judge generated responses")
    sp.add_argument("--config", default="config/models.yaml")
    sp.add_argument("--out", default="results")
    sp.add_argument("--run-name", default="phase2")
    sp.add_argument("--entries", default=None,
                    help="comma-separated entry ids to judge (default: all)")
    sp.add_argument("--dry-run", action="store_true")
    add_judge_model_args(sp)
    sp.add_argument("--aspects", default=None)
    sp.add_argument("--layers", type=int, default=1,
                    help="1 is recommended -- Phase 1 found layer 2 earns nothing")
    sp.add_argument("--window", type=int, default=2)
    sp.add_argument("--temperature", type=float, default=0.0)
    sp.add_argument("--max-tokens", type=int, default=8192)
    sp.add_argument("--parse-retries", type=int, default=2)
    sp.add_argument("--workers", type=int, default=8)
    sp.add_argument("--no-content", action="store_true")
    sp.add_argument("--think", dest="think", action="store_true", default=None,
                    help="ask the judge to reason before scoring (only ollama's native "
                         "API honours this -- see OllamaNativeClient)")
    sp.add_argument("--no-think", dest="think", action="store_false")
    sp.add_argument("--num-ctx", type=int, default=None,
                    help="ollama-only context window for the judge; left unset, ollama "
                         "auto-predicts one per request, which has been observed to "
                         "predict enormous values and thrash evicting/reloading the "
                         "judge model. Recommended whenever --judge-provider ollama.")
    sp.set_defaults(func=cmd_judge_responses)

    sp = sub.add_parser("leaderboard", help="Phase 2 stages 3-4: aggregate and report")
    sp.add_argument("--config", default="config/models.yaml")
    sp.add_argument("--out", default="results")
    sp.add_argument("--run-name", default="phase2")
    sp.add_argument("--calibration", default="results/calibration/calibration.json",
                    help="Phase 1 output, for per-family judge reliability flags")
    sp.add_argument("--all-families", action="store_true",
                    help="score on every family, including ones the judge is weak on")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--judge-model", default="deepseek-v4-flash")
    sp.add_argument("--calibrated-judge", default="deepseek-v4-flash")
    sp.set_defaults(func=cmd_leaderboard)

    sp = sub.add_parser("run", help="one shot: check -> generate -> judge -> report")
    sp.add_argument("--config", default="config/models.yaml",
                    help="tested models and leaderboard entries; add yours here")
    sp.add_argument("--judges-config", default="config/judges.yaml",
                    help="judge registry with shipped calibrations")
    sp.add_argument("--judges", default=None,
                    help="comma-separated judge ids from the registry (default: the registry's "
                         "default). An uncalibrated judge is written provider/model and needs "
                         "--allow-uncalibrated")
    sp.add_argument("--allow-uncalibrated", action="store_true",
                    help="permit a judge with no Phase 1 calibration (report carries a warning)")
    sp.add_argument("--entries", default=None,
                    help="comma-separated entry ids to include (default: all in config)")
    sp.add_argument("--data", default="data/LLMEval2_benchmark.json")
    sp.add_argument("--limit", type=int, default=450,
                    help="prompts; 450 = 30 per family, what the shipped baselines used")
    sp.add_argument("--seed", type=int, default=0,
                    help="keep 0 to reuse the shipped baseline generations and judgements")
    sp.add_argument("--out", default="results")
    sp.add_argument("--run-name", default=None,
                    help="output dir under --out (default: run-<tested model id(s)>, "
                         "e.g. run-my-model; run-baseline if nothing new is tested)")
    sp.add_argument("--provider", default="ollama",
                    choices=["ollama", "vllm", "openai", "openrouter", "deepseek", "gemini", "mock"],
                    help="generation provider for models without their own `provider:`")
    sp.add_argument("--base-url", default=None, help="endpoint for the default provider")
    sp.add_argument("--workers", type=int, default=4, help="concurrent generation requests")
    sp.add_argument("--judge-workers", type=int, default=8, help="concurrent judging units")
    sp.add_argument("--max-tokens", type=int, default=8192, help="judge reply cap")
    sp.add_argument("--reliable-only", action="store_true",
                    help="headline scores on the judge's reliable task families only "
                         "(default: all families)")
    sp.add_argument("--ignore-gate", action="store_true",
                    help="judge even if the generation quality gate fails")
    sp.add_argument("--dry-run", action="store_true", help="print the plan, make no calls")
    sp.set_defaults(func=cmd_run)


    sp = sub.add_parser("selftest", help="offline end-to-end check (no API key, no data)")
    sp.add_argument("--limit", type=int, default=12)
    sp.add_argument("--out", default="results")
    sp.set_defaults(func=cmd_selftest)

    args = p.parse_args()
    try:
        return args.func(args)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        print(f"\nError: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Progress is cached — rerun the same command to resume.",
              file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
