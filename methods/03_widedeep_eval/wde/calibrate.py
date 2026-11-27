"""
Stage 0 -- calibrate the judge against human labels.

LLMEval2 carries *pairwise* human preferences, while this judge is *pointwise*.
The bridge: score both responses independently, then compare the two scores to
derive an implied preference, and check that against the human's verdict. This
validates a pointwise judge using pairwise labels, which is what makes it
defensible to then point the same judge at brand-new models.

Nothing here is trusted until the report says the agreement is real.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .data import Label, Sample
from .judge import JudgeConfig, JudgeResult, NeuronResult, calls_per_response, judge_response
from .providers import Client

TIE_EPSILONS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def config_fingerprint(client_model: str, cfg: JudgeConfig, prompt_version: str) -> str:
    """Identifies a judging configuration, so cached results are never reused across configs."""
    payload = json.dumps(
        {
            "model": client_model,
            "aspects": [a.key for a in cfg.aspects],
            "n_layers": cfg.n_layers,
            "window_size": cfg.window_size,
            "temperature": cfg.temperature,
            "prompt_version": prompt_version,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _cache_key(sample_id: str, response_idx: int, fingerprint: str) -> str:
    return f"{sample_id}|{response_idx}|{fingerprint}"


def load_cache(path: Path) -> Dict[str, JudgeResult]:
    """Reload previously completed judgements so a crashed run is not re-paid for."""
    if not path.exists():
        return {}
    cache: Dict[str, JudgeResult] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # tolerate a torn final line from an interrupted run
        res = JudgeResult(sample_id=rec["sample_id"], response_idx=rec["response_idx"])
        for n in rec["neurons"]:
            res.neurons.append(
                NeuronResult(
                    aspect_key=n["aspect"],
                    layer=n["layer"],
                    score=math.nan if n["score"] is None else float(n["score"]),
                    content=n.get("content", ""),
                    truncated=bool(n.get("truncated", False)),
                )
            )
        cache[_cache_key(rec["sample_id"], rec["response_idx"], rec["fingerprint"])] = res
    return cache


def implied_preference(score1: float, score2: float, epsilon: float) -> Label:
    """Convert two pointwise scores into a preference, with a tie band."""
    if math.isnan(score1) or math.isnan(score2):
        return "unknown"
    diff = score1 - score2
    if abs(diff) <= epsilon:
        return "tie"
    return "response1" if diff > 0 else "response2"


def cohens_kappa(pairs: List[Tuple[str, str]]) -> float:
    """Cohen's kappa over (truth, prediction) pairs. Returns NaN if undefined."""
    if not pairs:
        return math.nan
    n = len(pairs)
    labels = sorted({l for p in pairs for l in p})
    observed = sum(1 for t, p in pairs if t == p) / n
    truth_dist = Counter(t for t, _ in pairs)
    pred_dist = Counter(p for _, p in pairs)
    expected = sum((truth_dist[l] / n) * (pred_dist[l] / n) for l in labels)
    if math.isclose(expected, 1.0):
        return math.nan
    return (observed - expected) / (1 - expected)


def pick_tie_matched_epsilon(
    sweep: List[dict], observed_tie_rate: float
) -> dict:
    """
    Choose the tie threshold whose predicted tie rate best matches the humans'.

    Selecting the epsilon that MAXIMISES kappa, then reporting that maximum, is
    circular -- the threshold is tuned on the same data it is scored on, so the
    number is an upper bound rather than an estimate. Matching the tie rate to the
    observed human tie rate is a criterion that does not look at agreement at all,
    so the resulting kappa stays honest.
    """
    usable = [r for r in sweep if r.get("n") and not math.isnan(r.get("kappa", math.nan))]
    if not usable:
        return sweep[0] if sweep else {"epsilon": 0.0, "n": 0, "kappa": math.nan,
                                       "accuracy_3class": math.nan, "accuracy_2class": math.nan}
    return min(
        usable,
        key=lambda r: abs(r.get("predicted_tie_rate", 0.0) - observed_tie_rate),
    )


@dataclass
class CalibrationResult:
    n_samples: int
    n_evaluated: int
    best_epsilon: float
    observed_tie_rate: float
    sweep_max_epsilon: float
    sweep_max_kappa: float
    accuracy_3class: float
    accuracy_2class: float
    kappa: float
    epsilon_sweep: List[dict]
    per_aspect: List[dict]
    per_dataset: List[dict]
    score_distribution: dict
    parse_failure_rate: float
    truncation_rate: float
    usage: dict
    layer_comparison: dict

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _score_pairs(
    judged: Dict[str, Tuple[JudgeResult, JudgeResult]],
    samples_by_id: Dict[str, Sample],
    layer: Optional[int],
    aspect_key: Optional[str] = None,
) -> List[Tuple[Label, float, float, str]]:
    """(human_label, score1, score2, dataset) for each judged sample."""
    out = []
    for sid, (r1, r2) in judged.items():
        s = samples_by_id[sid]
        if aspect_key:
            a1 = r1.scores_by_aspect(layer=layer).get(aspect_key, math.nan)
            a2 = r2.scores_by_aspect(layer=layer).get(aspect_key, math.nan)
        else:
            a1, a2 = r1.overall(layer=layer), r2.overall(layer=layer)
        out.append((s.human, a1, a2, s.dataset))
    return out


def _evaluate(pairs: List[Tuple[Label, float, float, str]], epsilon: float) -> dict:
    usable = [(h, s1, s2, d) for h, s1, s2, d in pairs if not (math.isnan(s1) or math.isnan(s2))]
    preds = [(h, implied_preference(s1, s2, epsilon)) for h, s1, s2, _ in usable]
    if not preds:
        return {"epsilon": epsilon, "n": 0, "accuracy_3class": math.nan,
                "accuracy_2class": math.nan, "kappa": math.nan}

    acc3 = sum(1 for t, p in preds if t == p) / len(preds)
    non_tie = [(t, p) for t, p in preds if t != "tie" and p != "tie"]
    acc2 = (sum(1 for t, p in non_tie if t == p) / len(non_tie)) if non_tie else math.nan
    return {
        "epsilon": epsilon,
        "n": len(preds),
        "accuracy_3class": acc3,
        "accuracy_2class": acc2,
        "kappa": cohens_kappa(preds),
        "predicted_tie_rate": sum(1 for _, p in preds if p == "tie") / len(preds),
    }


def run_calibration(
    client: Client,
    samples: List[Sample],
    cfg: JudgeConfig,
    out_dir: Path,
    workers: int = 8,
    progress: bool = True,
) -> CalibrationResult:
    from .prompts import PROMPT_VERSION

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "judgements.jsonl"
    fingerprint = config_fingerprint(client.model, cfg, PROMPT_VERSION)
    cache = load_cache(cache_path)

    # Build the work list: two judging units (one per response) for each sample.
    units: List[Tuple[Sample, int]] = []
    for s in samples:
        for idx in (1, 2):
            if _cache_key(s.sample_id, idx, fingerprint) not in cache:
                units.append((s, idx))

    n_cached = len(samples) * 2 - len(units)
    if progress:
        est_calls = len(units) * calls_per_response(cfg)
        print(
            f"Calibrating on {len(samples)} samples "
            f"({len(units)} judging units to run, {n_cached} reused from cache).\n"
            f"Estimated judge calls: {est_calls:,}"
        )

    results: Dict[str, JudgeResult] = dict(cache)
    if units:
        fh = cache_path.open("a", encoding="utf-8")
        write_lock = __import__("threading").Lock()

        def work(unit: Tuple[Sample, int]) -> Tuple[str, JudgeResult]:
            s, idx = unit
            res = judge_response(
                client=client,
                query=s.query,
                response=s.response(idx),
                dataset=s.dataset,
                cfg=cfg,
                sample_id=s.sample_id,
                response_idx=idx,
            )
            rec = res.to_dict()
            rec["fingerprint"] = fingerprint
            with write_lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            return _cache_key(s.sample_id, idx, fingerprint), res

        try:
            iterator = None
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(work, u) for u in units]
                if progress:
                    try:
                        from tqdm import tqdm
                        iterator = tqdm(as_completed(futures), total=len(futures), desc="judging")
                    except ImportError:
                        iterator = as_completed(futures)
                else:
                    iterator = as_completed(futures)
                for fut in iterator:
                    key, res = fut.result()
                    results[key] = res
        finally:
            fh.close()

    # Pair up the two judgements per sample.
    samples_by_id = {s.sample_id: s for s in samples}
    judged: Dict[str, Tuple[JudgeResult, JudgeResult]] = {}
    for s in samples:
        k1 = _cache_key(s.sample_id, 1, fingerprint)
        k2 = _cache_key(s.sample_id, 2, fingerprint)
        if k1 in results and k2 in results:
            judged[s.sample_id] = (results[k1], results[k2])

    final_layer = cfg.n_layers
    pairs = _score_pairs(judged, samples_by_id, layer=final_layer)

    # Sweep the tie threshold, but do NOT report its maximum as the result.
    sweep = [_evaluate(pairs, eps) for eps in TIE_EPSILONS]
    valid = [r for r in sweep if not math.isnan(r["kappa"])]
    sweep_max = max(valid, key=lambda r: r["kappa"]) if valid else sweep[0]

    # Headline epsilon is chosen by matching the human tie rate -- a criterion that
    # never inspects agreement, so the reported kappa is not self-selected.
    labels_here = [samples_by_id[sid].human for sid in judged]
    observed_tie_rate = (
        sum(1 for l in labels_here if l == "tie") / len(labels_here) if labels_here else 0.0
    )
    best = pick_tie_matched_epsilon(sweep, observed_tie_rate)

    # Which single aspect predicts human preference best on its own?
    per_aspect = []
    for a in cfg.aspects:
        a_pairs = _score_pairs(judged, samples_by_id, layer=final_layer, aspect_key=a.key)
        ev = _evaluate(a_pairs, best["epsilon"])
        per_aspect.append({"aspect": a.key, **{k: v for k, v in ev.items() if k != "epsilon"}})
    per_aspect.sort(key=lambda r: (-(r["kappa"] if not math.isnan(r["kappa"]) else -9)))

    # Per task family.
    by_ds: Dict[str, List] = defaultdict(list)
    for p in pairs:
        by_ds[p[3]].append(p)
    per_dataset = []
    for ds, ps in sorted(by_ds.items()):
        ev = _evaluate(ps, best["epsilon"])
        per_dataset.append({"dataset": ds, **{k: v for k, v in ev.items() if k != "epsilon"}})
    per_dataset.sort(key=lambda r: -r["n"])

    # Does the deep layer actually change anything? (the paper's core claim)
    layer_comparison = {}
    for layer in range(1, cfg.n_layers + 1):
        lp = _score_pairs(judged, samples_by_id, layer=layer)
        layer_comparison[f"layer_{layer}"] = _evaluate(lp, best["epsilon"])

    # Score distribution -- the compression check.
    all_scores = [
        n.score
        for r1, r2 in judged.values()
        for r in (r1, r2)
        for n in r.neurons
        if not math.isnan(n.score)
    ]
    total_neurons = sum(len(r.neurons) for r1, r2 in judged.values() for r in (r1, r2))
    n_failures = sum(r.n_parse_failures for r1, r2 in judged.values() for r in (r1, r2))
    n_truncated = sum(r.n_truncated for r1, r2 in judged.values() for r in (r1, r2))

    dist = {}
    if all_scores:
        hist = Counter(int(round(s)) for s in all_scores)
        dist = {
            "n_scores": len(all_scores),
            "mean": round(statistics.mean(all_scores), 3),
            "stdev": round(statistics.pstdev(all_scores), 3) if len(all_scores) > 1 else 0.0,
            "min": min(all_scores),
            "max": max(all_scores),
            "histogram": {str(k): hist[k] for k in sorted(hist)},
            "share_in_6_to_8_band": round(
                sum(1 for s in all_scores if 6 <= s <= 8) / len(all_scores), 3
            ),
        }

    return CalibrationResult(
        n_samples=len(samples),
        n_evaluated=len(judged),
        best_epsilon=best["epsilon"],
        observed_tie_rate=observed_tie_rate,
        sweep_max_epsilon=sweep_max["epsilon"],
        sweep_max_kappa=sweep_max["kappa"],
        accuracy_3class=best["accuracy_3class"],
        accuracy_2class=best["accuracy_2class"],
        kappa=best["kappa"],
        epsilon_sweep=sweep,
        per_aspect=per_aspect,
        per_dataset=per_dataset,
        score_distribution=dist,
        parse_failure_rate=(n_failures / total_neurons) if total_neurons else 0.0,
        truncation_rate=(n_truncated / total_neurons) if total_neurons else 0.0,
        usage=client.usage.summary(),
        layer_comparison=layer_comparison,
    )
