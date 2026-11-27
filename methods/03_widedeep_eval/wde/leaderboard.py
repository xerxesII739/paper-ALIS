"""
Phase 2 stages 3 and 4 -- aggregate judgements into a leaderboard and report it.

Three choices here are deliberate:

* **Per-prompt z-normalisation.** Raw means are contaminated by which prompts a
  model happened to face. Normalising each prompt across entries first removes
  question difficulty and leaves relative standing.
* **Bootstrap confidence intervals over prompts.** Without them a 0.1 gap reads
  as a ranking. With them, statistical ties can be stated as ties.
* **Per-family reliability flags.** Phase 1 measured how well this judge agrees
  with humans per task family (kappa 0.11 to 0.80). Families where the judge is
  weak are marked, and the headline ranking uses only the reliable ones. A
  benchmark that states where its own judge can be trusted is more useful than
  one that pretends uniform competence.
"""
from __future__ import annotations

import json
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .judge_responses import EntryJudgement

# A family is "reliable" when the judge's Phase 1 agreement with humans reached this.
RELIABILITY_THRESHOLD = 0.4


def load_family_reliability(calibration_json: Optional[Path]) -> Dict[str, float]:
    """Per-family judge kappa from a Phase 1 calibration run."""
    if not calibration_json or not Path(calibration_json).exists():
        return {}
    data = json.loads(Path(calibration_json).read_text(encoding="utf-8"))
    return {r["dataset"]: r["kappa"] for r in data.get("per_dataset", [])}


def _mean(xs: List[float]) -> float:
    xs = [x for x in xs if not math.isnan(x)]
    return sum(xs) / len(xs) if xs else math.nan


def z_normalise(
    by_prompt: Dict[str, Dict[str, float]]
) -> Dict[str, Dict[str, float]]:
    """
    For each prompt, convert entry scores to z-scores across entries.

    Cancels per-question difficulty: a hard prompt where everyone scores 4 and an
    easy one where everyone scores 8 contribute equally to relative standing.
    Prompts where every entry scored identically carry no information and become 0.
    """
    out: Dict[str, Dict[str, float]] = {}
    for pid, scores in by_prompt.items():
        vals = [v for v in scores.values() if not math.isnan(v)]
        if len(vals) < 2:
            out[pid] = {k: 0.0 for k in scores}
            continue
        mu = statistics.mean(vals)
        sd = statistics.pstdev(vals)
        if sd == 0:
            out[pid] = {k: 0.0 for k in scores}
        else:
            out[pid] = {
                k: (v - mu) / sd if not math.isnan(v) else math.nan
                for k, v in scores.items()
            }
    return out


def bootstrap_ci(
    per_prompt: Dict[str, float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile CI for an entry's mean, resampling prompts with replacement."""
    vals = [v for v in per_prompt.values() if not math.isnan(v)]
    if len(vals) < 2:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    means = []
    n = len(vals)
    for _ in range(n_boot):
        means.append(sum(rng.choice(vals) for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(int((1 - alpha / 2) * n_boot), n_boot - 1)]
    return (lo, hi)


@dataclass
class EntryResult:
    entry_id: str
    display: str
    model_id: str
    params_b: float
    released: str
    field_used: str
    n_prompts: int
    overall_raw: float
    overall_z: float
    ci_low: float
    ci_high: float
    per_aspect: Dict[str, float]
    per_family: Dict[str, float]
    mean_response_chars: float
    length_score_corr: float
    parse_failure_rate: float


def _pearson(xs: List[float], ys: List[float]) -> float:
    pts = [(x, y) for x, y in zip(xs, ys) if not (math.isnan(x) or math.isnan(y))]
    if len(pts) < 3:
        return math.nan
    xs2 = [p[0] for p in pts]
    ys2 = [p[1] for p in pts]
    mx, my = statistics.mean(xs2), statistics.mean(ys2)
    num = sum((x - mx) * (y - my) for x, y in pts)
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs2))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys2))
    return num / (dx * dy) if dx and dy else math.nan


def aggregate(
    judgements: List[EntryJudgement],
    entry_meta: Dict[str, dict],
    reliability: Dict[str, float],
    reliable_only: bool = True,
    seed: int = 0,
) -> Tuple[List[EntryResult], dict]:
    """Turn raw judgements into ranked entry results plus run-level diagnostics."""
    by_entry: Dict[str, List[EntryJudgement]] = defaultdict(list)
    for j in judgements:
        by_entry[j.entry_id].append(j)

    # overall score per (prompt, entry), for z-normalisation
    by_prompt: Dict[str, Dict[str, float]] = defaultdict(dict)
    for j in judgements:
        by_prompt[j.prompt_id][j.entry_id] = j.overall()
    z = z_normalise(by_prompt)

    families = sorted({j.dataset for j in judgements})
    reliable_families = [f for f in families
                         if reliability.get(f, math.nan) >= RELIABILITY_THRESHOLD]
    # With no calibration file, treat everything as usable rather than nothing.
    scoring_families = reliable_families if (reliable_only and reliable_families) else families

    results: List[EntryResult] = []
    for eid, js in by_entry.items():
        meta = entry_meta.get(eid, {})
        scored = [j for j in js if j.dataset in scoring_families]

        z_by_prompt = {
            j.prompt_id: z.get(j.prompt_id, {}).get(eid, math.nan) for j in scored
        }
        lo, hi = bootstrap_ci(z_by_prompt, seed=seed)

        aspects: Dict[str, List[float]] = defaultdict(list)
        for j in scored:
            for k, v in j.scores_by_aspect().items():
                aspects[k].append(v)

        fam: Dict[str, List[float]] = defaultdict(list)
        for j in js:
            fam[j.dataset].append(j.overall())

        total_neurons = sum(len(j.neurons) for j in js)
        fails = sum(j.n_parse_failures for j in js)

        results.append(
            EntryResult(
                entry_id=eid,
                display=meta.get("display", eid),
                model_id=meta.get("model", ""),
                params_b=meta.get("params_b", 0),
                released=meta.get("released", ""),
                field_used=meta.get("field", ""),
                n_prompts=len(scored),
                overall_raw=_mean([j.overall() for j in scored]),
                overall_z=_mean(list(z_by_prompt.values())),
                ci_low=lo,
                ci_high=hi,
                per_aspect={k: _mean(v) for k, v in aspects.items()},
                per_family={k: _mean(v) for k, v in fam.items()},
                mean_response_chars=_mean([float(j.response_chars) for j in js]),
                length_score_corr=_pearson(
                    [float(j.response_chars) for j in js],
                    [j.overall() for j in js],
                ),
                parse_failure_rate=(fails / total_neurons) if total_neurons else 0.0,
            )
        )

    results.sort(key=lambda r: (-r.overall_z if not math.isnan(r.overall_z) else 1))

    diagnostics = {
        "n_entries": len(results),
        "n_prompts": len(by_prompt),
        "families_all": families,
        "families_reliable": reliable_families,
        "families_scored": scoring_families,
        "reliability": reliability,
        "reliable_only": reliable_only,
        "threshold": RELIABILITY_THRESHOLD,
    }
    return results, diagnostics



def _spearman(xs: List[float], ys: List[float]) -> float:
    """Rank correlation -- robust to the non-linear relationship length/score usually has."""
    pts = [(x, y) for x, y in zip(xs, ys) if not (math.isnan(x) or math.isnan(y))]
    if len(pts) < 3:
        return math.nan

    def ranks(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(order):          # average ranks within ties
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    return _pearson(ranks([p[0] for p in pts]), ranks([p[1] for p in pts]))


def _fmt(x: float, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def overlapping(a: EntryResult, b: EntryResult) -> bool:
    """True when two entries' confidence intervals overlap -- a statistical tie."""
    if any(math.isnan(v) for v in (a.ci_low, a.ci_high, b.ci_low, b.ci_high)):
        return False
    return not (a.ci_low > b.ci_high or b.ci_low > a.ci_high)


def render_leaderboard(
    results: List[EntryResult],
    diag: dict,
    judge_model: str,
    calibrated_judge: Optional[str] = None,
) -> str:
    L, a = [], None
    a = L.append

    a("# Small open-weight model leaderboard")
    a("")
    a(f"Judge: `{judge_model}`  ")
    a(f"Entries: {diag['n_entries']} · Prompts: {diag['n_prompts']}")
    a("")

    if calibrated_judge and judge_model != calibrated_judge:
        a(f"> **Warning: uncalibrated judge.** Phase 1 validated `{calibrated_judge}`, but this")
        a(f"> run used `{judge_model}`. The per-family reliability flags below were measured on")
        a("> the calibrated judge and may not hold. Recalibrate before trusting these rankings.")
        a("")

    if diag["reliable_only"] and diag["families_reliable"]:
        a(f"Headline scores use only the **{len(diag['families_scored'])} task families where")
        a(f"the judge's Phase 1 agreement with humans reached kappa "
          f"{diag['threshold']}**. Weak families are still reported below, separately.")
    elif diag.get("reliability"):
        weak = sorted(set(diag["families_all"]) - set(diag["families_reliable"]))
        a(f"Headline scores use **all {len(diag['families_all'])}** task families. The judge's "
          f"Phase 1 agreement with humans was below kappa {diag['threshold']} on "
          f"{len(weak)} of them ({', '.join(weak) or 'none'}), marked ⚠ below.")
    else:
        a("Headline scores use **all** task families. No calibration file was supplied, "
          "so the judge's per-family reliability is unverified.")
    a("")

    a("## Leaderboard")
    a("")
    a("Score is z-normalised per prompt, so 0 is the average entry. CI is a 95% bootstrap")
    a("interval over prompts — **overlapping intervals mean a statistical tie, not a ranking**.")
    a("")
    a("| # | Entry | Size | Released | Score (z) | 95% CI | Raw 1-10 | n |")
    a("|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(results, 1):
        size = f"{r.params_b:g}B" if r.params_b else "—"
        ci = f"[{_fmt(r.ci_low, 2)}, {_fmt(r.ci_high, 2)}]"
        a(f"| {i} | {r.display} | {size} | {r.released or '—'} | "
          f"**{_fmt(r.overall_z, 2)}** | {ci} | {_fmt(r.overall_raw, 2)} | {r.n_prompts} |")
    a("")

    ties = [(a_.display, b_.display) for i, a_ in enumerate(results)
            for b_ in results[i + 1:] if overlapping(a_, b_)]
    if ties:
        a("**Statistical ties** (overlapping CIs — do not report these as ordered):")
        for x, y in ties[:12]:
            a(f"- {x} ≈ {y}")
        a("")

    a("## Per aspect (raw 1-10)")
    a("")
    aspect_keys = sorted({k for r in results for k in r.per_aspect})
    a("| Entry | " + " | ".join(aspect_keys) + " |")
    a("|---" * (len(aspect_keys) + 1) + "|")
    for r in results:
        a(f"| {r.display} | " +
          " | ".join(_fmt(r.per_aspect.get(k, math.nan), 2) for k in aspect_keys) + " |")
    a("")

    a("## Per task family (raw 1-10)")
    a("")
    a("Families the judge was weak on in Phase 1 are marked ⚠ and excluded from the headline.")
    a("")
    fams = diag["families_all"]
    rel = diag["reliability"]
    hdr = []
    for f in fams:
        k = rel.get(f)
        mark = "" if (k is not None and k >= diag["threshold"]) else " ⚠"
        hdr.append(f"{f}{mark}")
    a("| Entry | " + " | ".join(hdr) + " |")
    a("|---" * (len(fams) + 1) + "|")
    for r in results:
        a(f"| {r.display} | " +
          " | ".join(_fmt(r.per_family.get(f, math.nan), 2) for f in fams) + " |")
    a("")
    if rel:
        a("Judge reliability per family (Phase 1 kappa vs human labels):")
        a("")
        a("| Family | kappa | used in headline |")
        a("|---|---|---|")
        for f in sorted(fams, key=lambda x: -(rel.get(x) or -9)):
            k = rel.get(f)
            a(f"| {f} | {_fmt(k, 3) if k is not None else 'n/a'} | "
              f"{'yes' if f in diag['families_scored'] else 'no'} |")
        a("")

    a("## Length-bias diagnostic")
    a("")
    a("Two questions. First, across entries: **is this leaderboard just ranking by verbosity?**")
    a("Second, within each entry: does that model score better on its own longer answers?")
    a("")
    # Across entries: rank correlation between mean length and final score.
    lens = [r.mean_response_chars for r in results]
    zs = [r.overall_z for r in results]
    rho = _spearman(lens, zs)
    a(f"**Across entries, Spearman(mean length, score) = {_fmt(rho, 3)}.**")
    if not math.isnan(rho) and abs(rho) >= 0.8:
        a("")
        a("> That is close to a perfect rank correlation. The ranking is largely explained by")
        a("> response length alone, which is the classic LLM-judge length bias. Treat the")
        a("> ordering as suspect until you check whether longer answers here are genuinely")
        a("> better, e.g. by comparing entries of similar length.")
    elif not math.isnan(rho) and abs(rho) >= 0.5:
        a("")
        a("> Moderate. Length explains part of the ranking; worth noting as a caveat.")
    a("")
    a("| Entry | mean chars | corr(length, score) within entry |")
    a("|---|---|---|")
    for r in results:
        a(f"| {r.display} | {r.mean_response_chars:.0f} | {_fmt(r.length_score_corr, 3)} |")
    a("")
    a("`n/a` within an entry means its responses were all near-identical in length, so the")
    a("correlation is undefined — not that no bias exists.")
    a("")

    think = [r for r in results if r.field_used == "full"]
    nothink = [r for r in results if r.field_used == "answer_only"]
    pairs = [(t, n) for t in think for n in nothink if t.model_id == n.model_id]
    if pairs:
        a("## Thinking shown vs stripped")
        a("")
        a("Identical generations, judged two ways — so any difference is a *judging* effect,")
        a("not a model-quality effect.")
        a("")
        a("| Model | thinking shown | answer only | delta | chars shown | chars stripped |")
        a("|---|---|---|---|---|---|")
        for t, n in pairs:
            d = t.overall_z - n.overall_z
            a(f"| {t.model_id} | {_fmt(t.overall_z, 2)} | {_fmt(n.overall_z, 2)} | "
              f"{d:+.2f} | {t.mean_response_chars:.0f} | {n.mean_response_chars:.0f} |")
        a("")
        a("If the thinking-shown entry scores higher **and** is much longer, length bias is the")
        a("first explanation to rule out before crediting visible reasoning.")
        a("")

    bad = [r for r in results if r.parse_failure_rate > 0.05]
    if bad:
        a("## Warning: parse failures")
        a("")
        for r in bad:
            a(f"- {r.display}: {r.parse_failure_rate:.1%} of judge calls unparseable")
        a("")

    a("## Confounds to state when reporting these results")
    a("")
    a("1. **Size spread** — part of any ranking is parameter count, not family quality.")
    a("2. **Vintage spread** — newer models may simply be newer, not better designed.")
    a("3. **Contamination** — LLMEval² predates several of these models and may be in "
      "their training data.")
    a("4. **Single judge** — self-preference bias is unmeasured unless a second judge was run.")
    a("")
    return "\n".join(L)


def write_leaderboard(
    results: List[EntryResult],
    diag: dict,
    judge_model: str,
    out_dir: Path,
    calibrated_judge: Optional[str] = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "leaderboard.json").write_text(
        json.dumps(
            {"results": [r.__dict__ for r in results], "diagnostics": diag},
            indent=2, default=str,
        ),
        encoding="utf-8",
    )
    p = out_dir / "leaderboard.md"
    p.write_text(render_leaderboard(results, diag, judge_model, calibrated_judge), encoding="utf-8")
    return p
