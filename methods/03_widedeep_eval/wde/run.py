"""
One-shot pipeline behind `python evaluate.py` and `python cli.py run`.

Chains the four Phase 2 stages -- check models, generate, judge, rank -- and
adds the two things that make it a single command rather than four:

* **Judge registry.** The judge is picked by id from config/judges.yaml, which
  carries the calibration done once by a maintainer. Users never calibrate.
* **Shipped baseline.** Each registry judge points at a finished run. Its
  generations and judgements are copied into the run's cache first, so the
  reference panel costs nothing; only the evaluated models are generated and
  judged, then ranked against the panel.

Judges run one after another, never concurrently: two local judges loaded into
the same GPU at once pushes Ollama into CPU offload.

Layout of a run:
    results/<run>/responses.jsonl               shared generations
    results/<run>/judges/<judge>/entry_judgements.jsonl
    results/run-<model(s)>/<model>/report.html        what the user opens
    results/run-<model(s)>/<model>/report.md
    results/run-<model(s)>/<model>/responses.jsonl    that model's answers
    results/run-<model(s)>/<model>/judgements/<judge>.jsonl
    results/run-<model(s)>/leaderboard/<judge>.md     full leaderboard, z-scores
    results/run-<model(s)>/run.log
    results/run-<model(s)>/.cache/                    merged working files for
                                                      resume; gitignored

Only the models being evaluated get a folder: the reference panel's data lives
once in results/baselines/, not copied into every run.
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .aspects import DEFAULT_TAXONOMY
from .data import Sample
from .generate import GenerationRecord, load_responses
from .judge import JudgeConfig
from .judge_responses import EntryJudgement, entry_fingerprint, load_judgements
from .judges import JudgeSpec
from .models import EntrySpec, ModelSpec
from .prompts import PROMPT_VERSION


def default_judge_cfg(judge: JudgeSpec, max_tokens: int = 8192, workers: int = 8) -> JudgeConfig:
    """The judging config for a registry judge: 5 aspects, its own layer count, temp 0."""
    return JudgeConfig(
        aspects=list(DEFAULT_TAXONOMY),
        n_layers=judge.layers,
        window_size=2,
        temperature=0.0,
        max_tokens=max_tokens,
        think=judge.think,
        num_ctx=judge.num_ctx,
    )


def _append_jsonl(path: Path, records: Sequence[dict]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def seed_responses(
    baseline_dir: Path,
    run_resp_path: Path,
    model_ids: Set[str],
    prompt_ids: Set[str],
) -> int:
    """Copy baseline generations for known models / selected prompts into the run."""
    src = baseline_dir / "responses.jsonl"
    if not src.exists():
        return 0
    have = load_responses(run_resp_path)
    added = []
    for line in src.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid, pid = rec.get("model_id"), rec.get("prompt_id")
        if mid in model_ids and pid in prompt_ids and f"{mid}|{pid}" not in have:
            added.append(rec)
            have[f"{mid}|{pid}"] = True  # type: ignore[assignment]
    _append_jsonl(run_resp_path, added)
    return len(added)


def seed_judgements(
    baseline_dir: Path,
    run_judge_path: Path,
    fingerprint: str,
    entry_ids: Set[str],
    prompt_ids: Set[str],
) -> Tuple[int, Set[str]]:
    """
    Copy baseline judgements whose fingerprint matches the current judging config.

    Returns (records added, entry ids that had any baseline judgement). A baseline
    made under a different config is ignored entirely -- silently reusing it would
    blend two judging setups into one leaderboard.
    """
    src = baseline_dir / "entry_judgements.jsonl"
    if not src.exists():
        return 0, set()
    have = load_judgements(run_judge_path)
    added, seen = [], set()
    for line in src.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("fingerprint") != fingerprint:
            continue
        eid, pid = rec.get("entry_id"), rec.get("prompt_id")
        if eid not in entry_ids or pid not in prompt_ids:
            continue
        seen.add(eid)
        key = f"{eid}|{pid}|{fingerprint}"
        if key not in have:
            added.append(rec)
            have[key] = True  # type: ignore[assignment]
    _append_jsonl(run_judge_path, added)
    return len(added), seen


def select_judgements(
    path: Path, fingerprint: str, prompt_ids: Set[str], entry_ids: Set[str]
) -> List[EntryJudgement]:
    """Only judgements from this config, on this prompt set, for entries in the config."""
    return [
        j for k, j in load_judgements(path).items()
        if k.endswith(f"|{fingerprint}") and j.prompt_id in prompt_ids and j.entry_id in entry_ids
    ]


def models_needing_generation(
    needed: Sequence[str], samples: Sequence[Sample], existing: Dict[str, GenerationRecord]
) -> List[str]:
    return [m for m in needed
            if any(f"{m}|{s.sample_id}" not in existing for s in samples)]


def entry_meta(models: Sequence[ModelSpec], entries: Sequence[EntrySpec]) -> Dict[str, dict]:
    by_model = {m.id: m for m in models}
    return {
        e.id: {
            "display": e.display, "model": e.model, "field": e.field,
            "params_b": by_model[e.model].params_b,
            "released": by_model[e.model].released,
        }
        for e in entries
    }


def judge_fingerprint(judge: JudgeSpec, cfg: JudgeConfig) -> str:
    return entry_fingerprint(judge.same_model_as or judge.model, cfg, PROMPT_VERSION)


# --- clients ------------------------------------------------------------------

API_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}
API_BASE_URL = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "deepseek": "https://api.deepseek.com",
    "openrouter": "https://openrouter.ai/api/v1",
    "vllm": "http://localhost:8000/v1",
}


def gen_client(model_tag: str, provider: str, base_url: Optional[str]):
    from .providers import build_judge_client
    # Generation can run far longer than judging (a full code-contests solution at
    # a large max_tokens/num_ctx budget can take minutes), so it needs more room
    # than the client's default 300s before treating a slow-but-healthy request as
    # dead -- observed missing (never-written) records once max_tokens/num_ctx were
    # raised to clear truncation, consistent with hitting that default.
    return build_judge_client(model=model_tag, provider=provider, base_url=base_url,
                              timeout=900.0)


def probe_client(model_tag: str, provider: str, base_url: Optional[str]):
    """Fast-failing client for the pre-flight check: 1 attempt, short timeout."""
    from .providers import MockClient, OllamaNativeClient, OpenAICompatibleClient
    if provider == "mock":
        return MockClient(model=model_tag)
    if provider == "anthropic":
        from .anthropic_provider import AnthropicClient
        return AnthropicClient(model=model_tag, max_retries=0, timeout=30.0)
    if provider == "ollama":
        # Probe the SAME endpoint generation will use. Probing the OpenAI-compat
        # port instead would verify a path this tool never takes, and would miss a
        # server whose native API is the broken one.
        url = base_url or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434"
        return OllamaNativeClient(model=model_tag, base_url=url, max_retries=1, timeout=10.0)
    key_env = API_KEY_ENV.get(provider, "VLLM_API_KEY")
    return OpenAICompatibleClient(
        model=model_tag,
        api_key=os.environ.get(key_env) or "not-needed",
        base_url=base_url or API_BASE_URL[provider],
        max_retries=1,
        timeout=30.0,
    )


def probe(targets: Sequence[Tuple[str, str, str]], base_url: Optional[str] = None,
          default_provider: str = "ollama") -> List[str]:
    """Short request per (label, provider, tag). Returns the labels that failed."""
    bad = []
    for label, provider, tag in targets:
        url = base_url if provider == default_provider else None
        try:
            # Not 1 token: OpenAI reasoning-family models (gpt-5.4-nano) reject a
            # request they cannot finish within max_tokens with a 400, which would
            # read as "unreachable" for a model that works fine.
            comp = probe_client(tag, provider, url).complete(
                [{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=64)
            ok = comp is not None
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  [FAIL] {provider}/{tag}  {type(e).__name__}: {str(e)[:160]}")
        if ok:
            print(f"  [ OK ] {label}: {provider}/{tag}")
        else:
            bad.append(label)
            hint = f"  -- pull it with: ollama pull {tag}" if provider == "ollama" else ""
            print(f"  [FAIL] {label}: {provider}/{tag}{hint}")
    return bad


# --- logging --------------------------------------------------------------------

class _Tee:
    def __init__(self, stream, fh):
        self._stream, self._fh = stream, fh

    def write(self, s):
        self._stream.write(s)
        self._fh.write(s)
        return len(s)

    def flush(self):
        self._stream.flush()
        self._fh.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


@contextmanager
def log_to(path: Path):
    """Mirror stdout/stderr into the run's log file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        old = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(sys.stdout, fh), _Tee(sys.stderr, fh)
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old


# --- the pipeline ---------------------------------------------------------------

def run_name_for(evaluated: Sequence[str]) -> str:
    """results/run-<model ids>: rerunning the same models resolves to the same folder."""
    return "run-" + "_".join(sorted(evaluated)) if evaluated else "run-baseline"


def _call_failures(path: Path, fingerprint: str, entry_ids: Set[str]) -> Set[str]:
    """
    Keys of judgements where a judge CALL failed (no reply at all), as opposed to
    a reply whose score would not parse. The first is an outage and worth
    retrying; the second is a property of the judge that calibration already
    measured, so re-asking until it parses would flatter it.

    Limited to `entry_ids` -- the models being evaluated. A failure inside the
    reference panel belongs to the baseline and is fixed there once, not re-paid
    by every run that seeds from it.
    """
    if not path.exists():
        return set()
    bad = set()
    for k, j in load_judgements(path).items():
        if (k.endswith(f"|{fingerprint}") and j.entry_id in entry_ids
                and any(n.score != n.score and not n.content for n in j.neurons)):
            bad.add(k)
    return bad


def _drop_judgements(path: Path, keys: Set[str]) -> None:
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if f"{rec['entry_id']}|{rec['prompt_id']}|{rec.get('fingerprint', '')}" not in keys:
            kept.append(line)
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def run_pipeline(
    *,
    models: List[ModelSpec],
    entries: List[EntrySpec],
    gen,
    evaluated_models: List[str],
    judges: List[JudgeSpec],
    registry: List[JudgeSpec],
    samples: List[Sample],
    run_dir: Path,
    seed: int = 0,
    default_provider: str = "ollama",
    base_url: Optional[str] = None,
    workers: int = 4,
    judge_workers: int = 8,
    max_tokens: int = 8192,
    reliable_only: bool = False,
    ignore_gate: bool = False,
    dry_run: bool = False,
    confirm=None,
) -> Tuple[int, List[Path]]:
    """
    Generate -> quality gate -> judge (one judge at a time) -> rank -> one report
    per evaluated model. Returns (exit code, report.html paths).

    `confirm`, if given, is called with the plan text after the estimate and must
    return True for anything to be spent.
    """
    from .final_report import JudgeRun, build_report, write_report
    from .generate import generate_for_model, render_validation, validate_generations
    from .judge_responses import judge_entries
    from .judges import describe
    from .leaderboard import aggregate, load_family_reliability, write_leaderboard
    from .models import models_used_by
    from .providers import build_judge_client

    by_id = {m.id: m for m in models}
    needed = models_used_by(entries)
    entry_ids = {e.id for e in entries}
    prompt_ids = {s.sample_id for s in samples}
    evaluated_entries = {e.id for e in entries if e.model in evaluated_models}

    cache = run_dir / ".cache"
    resp_path = cache / "responses.jsonl"
    timings_path = cache / "timings.json"

    def jpath_for(j: JudgeSpec) -> Path:
        return cache / "judges" / j.id / "entry_judgements.jsonl"

    cfgs = {j.id: default_judge_cfg(j, max_tokens=max_tokens, workers=judge_workers) for j in judges}
    fps = {j.id: judge_fingerprint(j, cfgs[j.id]) for j in judges}

    print(f"Run folder: {run_dir}")
    print(f"  Evaluating: {', '.join(by_id[m].display for m in evaluated_models) or '(none)'}")
    print(f"  Ranked against {len(entries) - len(evaluated_entries)} reference entries, "
          f"{len(samples)} prompts")
    for j in judges:
        print(f"  Judge: {describe(j)}, {j.layers} layer(s)")
    print()

    # --- seed the cache from the shipped baselines ------------------------------
    # Generations are judge-independent, so every registry baseline can supply
    # them -- even when the chosen judge has no baseline of its own.
    seeded_gen = 0
    for j in list(judges) + list(registry):
        if j.baseline:
            seeded_gen += seed_responses(Path(j.baseline), resp_path, set(needed), prompt_ids)
    seeded_j = 0
    for j in judges:
        if j.baseline:
            n, _ = seed_judgements(Path(j.baseline), jpath_for(j), fps[j.id], entry_ids, prompt_ids)
            seeded_j += n
    if seeded_gen or seeded_j:
        print(f"Reused {seeded_gen} answers and {seeded_j} judgements from results/baselines/.")

    # --- plan ------------------------------------------------------------------------
    existing = load_responses(resp_path)
    to_gen = models_needing_generation(needed, samples, existing)
    n_gen = sum(1 for m in to_gen for s in samples if f"{m}|{s.sample_id}" not in existing)
    n_calls = 0
    for j in judges:
        # Earlier failed calls on the evaluated models are re-judged, so drop them
        # (they hold no score) and let them count as pending below.
        stale = _call_failures(jpath_for(j), fps[j.id], evaluated_entries)
        if stale:
            _drop_judgements(jpath_for(j), stale)
        have = load_judgements(jpath_for(j))
        pending = 0
        for e in entries:
            for s in samples:
                if f"{e.id}|{s.sample_id}|{fps[j.id]}" in have:
                    continue
                rec = existing.get(f"{e.model}|{s.sample_id}")
                # A cached empty response is skipped by the judge, not billed.
                if rec is not None and not rec.field(e.field).strip():
                    continue
                pending += 1
        n_calls += pending * len(cfgs[j.id].aspects) * cfgs[j.id].n_layers
    plan = (f"Plan: {n_gen} answers to generate across {len(to_gen)} model(s); "
            f"~{n_calls:,} judge calls across {len(judges)} judge(s).")
    print(plan)
    if dry_run:
        print("Dry run -- stopping before any calls.")
        return 0, []

    # --- pre-flight: everything that will be called must answer ----------------------
    targets = [(m, by_id[m].provider_for(default_provider), by_id[m].tag) for m in to_gen]
    if n_calls:
        targets += [(f"judge {j.id}", j.provider, j.model) for j in judges]
    if targets:
        print("\nChecking that every model answers...")
        bad = probe(targets, base_url, default_provider)
        if bad:
            print(f"\n{len(bad)} unreachable: {bad}. Nothing was spent. Check the model id "
                  f"and API key, then rerun the same command.")
            return 1, []
    if (n_gen or n_calls) and confirm is not None and not confirm(plan):
        print("Cancelled. Nothing was spent.")
        return 1, []

    timings = _load_json(timings_path)
    timings.setdefault("generate", {})
    timings.setdefault("judge", {})

    # --- stage 1: generate ---------------------------------------------------------
    if to_gen:
        print()
        for mid in to_gen:
            spec = by_id[mid]
            provider = spec.provider_for(default_provider)
            url = base_url if provider == default_provider else None
            t0 = time.time()
            generate_for_model(
                client=gen_client(spec.tag, provider, url), spec=spec, samples=samples,
                cfg=gen, out_path=resp_path, workers=workers, existing=existing,
            )
            timings["generate"][mid] = timings["generate"].get(mid, 0) + time.time() - t0
            cache.mkdir(parents=True, exist_ok=True)
            timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
        existing = load_responses(resp_path)

    # Quality gate on the evaluated models. Baseline generations were gated when
    # they were produced; their few known empties are skipped by the judge.
    recs = [r for r in existing.values()
            if r.model_id in evaluated_models and r.prompt_id in prompt_ids]
    missing = [m for m in evaluated_models
               if sum(1 for r in recs if r.model_id == m) < len(samples)]
    if missing:
        print(f"\nSome answers could not be generated for: {missing} (see warnings above).")
        print("Rerun the same command to retry just those -- finished answers are kept.")
        return 1, []
    report = validate_generations(recs, by_id) if recs else {"ok": True, "models": []}
    print()
    print(render_validation(report))
    if not report["ok"] and not ignore_gate:
        print("\nStopping before judging: some answers are empty or cut off. Raise the")
        print("model's max_tokens and rerun (good answers are kept), or pass --ignore-gate")
        print("to judge anyway -- empty answers are skipped, cut-off ones are judged as-is.")
        return 1, []
    print()

    # --- stages 2-3: judge and rank, one judge at a time -----------------------------
    responses = {k: r for k, r in existing.items()
                 if r.model_id in needed and r.prompt_id in prompt_ids}
    meta = entry_meta(models, entries)
    runs: List[JudgeRun] = []
    lb_dir = run_dir / "leaderboard"
    for j in judges:
        cfg, fp, jpath = cfgs[j.id], fps[j.id], jpath_for(j)
        print(f"=== Judge: {describe(j)} ===")
        client = build_judge_client(model=j.model, provider=j.provider, timeout=900.0)
        client.fingerprint_model = j.same_model_as or j.model   # see JudgeSpec.same_model_as
        t0 = time.time()
        judge_entries(client=client, entries=entries, responses=responses, cfg=cfg,
                      out_path=jpath, workers=judge_workers)
        # Repair pass: re-judge answers where a judge call failed outright in THIS
        # pass (earlier failures were already dropped and counted in the plan).
        failed = _call_failures(jpath, fp, evaluated_entries)
        if failed:
            print(f"  Re-judging {len(failed)} answer(s) where a judge call failed...")
            _drop_judgements(jpath, failed)
            judge_entries(client=client, entries=entries, responses=responses, cfg=cfg,
                          out_path=jpath, workers=judge_workers)
        if client.usage.calls:
            timings["judge"][j.id] = timings["judge"].get(j.id, 0) + time.time() - t0
            cache.mkdir(parents=True, exist_ok=True)
            timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")

        judgements = select_judgements(jpath, fp, prompt_ids, entry_ids)
        reliability = load_family_reliability(Path(j.calibration) if j.calibration else None)
        results, diag = aggregate(judgements, meta, reliability,
                                  reliable_only=reliable_only, seed=seed)
        write_leaderboard(results, diag, j.model, jpath.parent,
                          calibrated_judge=None if j.calibrated
                          else "a registry judge (config/judges.yaml)")
        lb_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("md", "json"):
            (lb_dir / f"{j.id}.{ext}").write_text(
                (jpath.parent / f"leaderboard.{ext}").read_text(encoding="utf-8"), encoding="utf-8")
        weak = (sorted(set(diag.get("families_all", [])) - set(diag.get("families_reliable", [])))
                if reliability else [])
        by_entry: Dict[str, List[EntryJudgement]] = {}
        for x in judgements:
            by_entry.setdefault(x.entry_id, []).append(x)
        runs.append(JudgeRun(
            judge=j, results=results, kappa=j.calibration_summary()["kappa"],
            fingerprint=fp, n_layers=cfg.n_layers, n_aspects=len(cfg.aspects),
            weak_families=weak, judgements=by_entry,
            judge_seconds=timings["judge"].get(j.id),
            leaderboard_path=f"../leaderboard/{j.id}.md",
        ))
        print()

    # --- one folder + report per evaluated model -------------------------------------
    n_families = len({s.dataset for s in samples})
    reports: List[Path] = []
    for mid in evaluated_models:
        spec = by_id[mid]
        m_entries = [e for e in entries if e.model == mid]
        mdir = run_dir / mid
        m_recs = sorted((r for r in recs if r.model_id == mid), key=lambda r: r.prompt_id)
        mdir.mkdir(parents=True, exist_ok=True)
        with (mdir / "responses.jsonl").open("w", encoding="utf-8") as fh:
            for r in m_recs:
                fh.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
        (mdir / "judgements").mkdir(exist_ok=True)
        m_entry_ids = {e.id for e in m_entries}
        for run in runs:
            with (mdir / "judgements" / f"{run.judge.id}.jsonl").open("w", encoding="utf-8") as fh:
                for line in jpath_for(run.judge).read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if (rec.get("fingerprint") == run.fingerprint and rec["entry_id"] in m_entry_ids
                            and rec["prompt_id"] in prompt_ids):
                        fh.write(line + "\n")
        md, html_text = build_report(
            spec=spec, entries=m_entries, runs=runs, records=m_recs,
            evaluated_entry_ids=evaluated_entries, n_prompts=len(samples),
            n_families=n_families, gen_seconds=timings["generate"].get(mid),
            run_name=run_dir.name,
        )
        reports.append(write_report(mdir, md, html_text))
        print(f"Report for {spec.display}: {mdir / 'report.html'}")
    return 0, reports
