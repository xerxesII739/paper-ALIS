"""Render the calibration result as a readable Markdown report."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .calibrate import CalibrationResult

# Reference points from the WideDeep paper on LLMEval2 (GPT-4 class judge):
# single-judge baseline kappa 0.28, WideDeep 0.34.
PAPER_BASELINE_KAPPA = 0.28
PAPER_WIDEDEEP_KAPPA = 0.34


def _fmt(x: float, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{nd}f}"


# Below this many usable comparisons, kappa is too noisy to interpret at all.
MIN_N_FOR_KAPPA = 30
# Above this parse-failure rate, the surviving scores are a biased subsample.
MAX_TOLERABLE_PARSE_FAILURE = 0.05


def _verdict(kappa: float, parse_failure_rate: float = 0.0, n: int = 0) -> str:
    """
    Quality verdict, but only after the preconditions for measuring quality hold.

    Two gates come first, because a kappa computed on a broken or tiny run describes
    the breakage, not the judge.
    """
    if parse_failure_rate > MAX_TOLERABLE_PARSE_FAILURE:
        return (
            f"**INVALID — do not interpret these numbers.** {parse_failure_rate:.0%} of judge "
            f"calls produced no parseable score (target: under "
            f"{MAX_TOLERABLE_PARSE_FAILURE:.0%}). Every metric below is computed on the "
            f"surviving minority of calls, which is **not a random subsample** — replies get "
            f"dropped for reasons correlated with the content being judged, so the agreement "
            f"figures are biased by an unknown amount.\n\n"
            f"Fix the parse failures first, then rerun. See the truncation count under "
            f"'Cost and reliability': if truncations are high, the judge is being cut off by "
            f"`max_tokens` before it reaches the score line."
        )

    if n and n < MIN_N_FOR_KAPPA:
        return (
            f"**INCONCLUSIVE — sample too small.** Only {n} usable comparisons "
            f"(want at least {MIN_N_FOR_KAPPA}, ideally 150+). Kappa on this few samples has a "
            f"confidence interval wide enough to span most of its range, so the value below is "
            f"not evidence of anything either way. Rerun with a larger `--limit`."
        )

    if math.isnan(kappa):
        return ("**Cannot judge** — not enough usable comparisons. Check the parse-failure "
                "rate and the label decoding before rerunning.")
    if kappa >= PAPER_WIDEDEEP_KAPPA:
        return ("**Good.** Agreement is at or above the level the WideDeep paper reported on "
                "LLMEval² (0.34). The pointwise adaptation is holding up; proceed to Phase 2.")
    if kappa >= PAPER_BASELINE_KAPPA:
        return ("**Acceptable.** Agreement is in the range of the paper's single-judge baseline "
                "(0.28) but below its WideDeep result (0.34). Usable, but worth tuning the "
                "rubric anchors or adding a layer before trusting fine-grained rankings.")
    if kappa >= 0.15:
        return ("**Weak.** Better than chance, but well below the paper. Do not trust small gaps "
                "between models. Look at the score distribution below — compression is the usual "
                "culprit — and tighten the rubric anchors.")
    return ("**Poor.** Close to chance. Something is wrong: check the label decoding with "
            "`wde inspect`, the parse-failure rate, and whether the judge model is actually "
            "following the output format.")


def render_markdown(res: CalibrationResult, judge_model: str, run_name: str) -> str:
    L = []
    a = L.append

    a(f"# Judge calibration report — `{run_name}`")
    a("")
    a(f"Judge model: `{judge_model}`  ")
    a(f"Samples: {res.n_samples} requested, {res.n_evaluated} fully judged")
    a("")

    n_usable = res.epsilon_sweep[0]["n"] if res.epsilon_sweep else 0
    a("## Verdict")
    a("")
    a(_verdict(res.kappa, parse_failure_rate=res.parse_failure_rate, n=n_usable))
    a("")

    a("## Headline metrics")
    a("")
    a("| Metric | Value | Reference |")
    a("|---|---|---|")
    a(f"| Cohen's kappa | **{_fmt(res.kappa)}** | paper: 0.28 baseline / 0.34 WideDeep |")
    a(f"| Accuracy (3-class, incl. ties) | {_fmt(res.accuracy_3class)} | — |")
    a(f"| Accuracy (2-class, ties excluded) | {_fmt(res.accuracy_2class)} | 0.5 = chance |")
    a(f"| Tie threshold used (epsilon) | {res.best_epsilon} | tie-rate matched, not kappa-maximising |")
    a(f"| Human tie rate in this sample | {_fmt(res.observed_tie_rate)} | epsilon matched to this |")
    a(f"| (sweep max kappa, optimistic) | {_fmt(res.sweep_max_kappa)} at eps={res.sweep_max_epsilon} | upper bound only \u2014 see below |")
    a(f"| Usable comparisons | {n_usable} | want >= {MIN_N_FOR_KAPPA} |")
    a(f"| Parse-failure rate | {_fmt(res.parse_failure_rate)} | must be < {MAX_TOLERABLE_PARSE_FAILURE} |")
    a(f"| Truncated replies | {_fmt(res.truncation_rate)} | judge hit max_tokens |")
    a("")

    a("## Tie-threshold sweep")
    a("")
    a("How the metrics move as the score gap required to call a winner widens.")
    a("")
    a("> **Do not quote the best row here as your result.** Picking the epsilon that")
    a("> maximises kappa, on the same data you then score, is circular \u2014 it reports an")
    a("> upper bound, not an estimate. The headline above instead fixes epsilon by matching")
    a("> the judge's tie rate to the humans', a criterion that never looks at agreement.")
    a("")
    a("| epsilon | n | kappa | acc (3-class) | acc (2-class) | predicted tie rate |")
    a("|---|---|---|---|---|---|")
    for row in res.epsilon_sweep:
        a(
            f"| {row['epsilon']} | {row['n']} | {_fmt(row['kappa'])} | "
            f"{_fmt(row['accuracy_3class'])} | {_fmt(row['accuracy_2class'])} | "
            f"{_fmt(row.get('predicted_tie_rate', float('nan')))} |"
        )
    a("")

    a("## Does the deep layer help?")
    a("")
    a("WideDeep's central claim is that a second layer (panel discussion) beats a single pass.")
    a("If layer 2 is not above layer 1 here, the discussion step is not earning its cost.")
    a("")
    a("| Layer | kappa | acc (2-class) |")
    a("|---|---|---|")
    for name, ev in res.layer_comparison.items():
        a(f"| {name} | {_fmt(ev['kappa'])} | {_fmt(ev['accuracy_2class'])} |")
    a("")

    a("## Per-aspect predictive power")
    a("")
    a("How well each aspect predicts the human's preference *on its own*. A near-zero aspect")
    a("is contributing noise to the overall score and is a candidate for removal or rewording.")
    a("")
    a("| Aspect | kappa | acc (2-class) | n |")
    a("|---|---|---|---|")
    for row in res.per_aspect:
        a(f"| {row['aspect']} | {_fmt(row['kappa'])} | {_fmt(row['accuracy_2class'])} | {row['n']} |")
    a("")

    a("## Per task family")
    a("")
    a("| Dataset | n | kappa | acc (2-class) |")
    a("|---|---|---|---|")
    for row in res.per_dataset:
        a(f"| {row['dataset']} | {row['n']} | {_fmt(row['kappa'])} | {_fmt(row['accuracy_2class'])} |")
    a("")

    a("## Score distribution (compression check)")
    a("")
    d = res.score_distribution
    if d:
        a(f"- Mean {d['mean']}, stdev {d['stdev']}, range {d['min']}-{d['max']}")
        a(f"- Share of scores in the 6-8 band: **{d['share_in_6_to_8_band']}**")
        a("")
        a("| Score | Count |")
        a("|---|---|")
        for k, v in d["histogram"].items():
            a(f"| {k} | {v} |")
        a("")
        if d["share_in_6_to_8_band"] > 0.7:
            a("> The judge is compressing scores into the middle of the range. The rubric anchors")
            a("> are not biting hard enough — sharpen the 1-2 and 9-10 bands, or the leaderboard")
            a("> will struggle to separate models.")
        elif d["stdev"] < 1.0:
            a("> Low spread. Models will be hard to tell apart; consider sharpening the anchors.")
        a("")
    else:
        a("_No scores parsed._")
        a("")

    a("## Cost and reliability")
    a("")
    for k, v in res.usage.items():
        a(f"- {k}: {v}")
    a("")
    if res.truncation_rate > 0.02:
        a(f"> **{res.truncation_rate:.0%} of judge replies were cut off by `max_tokens`.** The")
        a("> judge writes its evidence before the score, so a truncated reply loses the score")
        a("> line entirely. Raise `--max-tokens`, or shorten the evidence the prompt asks for.")
        a("")

    a("## What to do next")
    a("")
    a("1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).")
    a("2. Drop or reword any aspect whose standalone kappa is near zero.")
    a("3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.")
    a("4. Re-run with a second judge model to check the result is not judge-specific.")
    a("")
    return "\n".join(L)


def write_report(res: CalibrationResult, judge_model: str, run_name: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calibration.json").write_text(
        json.dumps(res.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    md_path = out_dir / "calibration_report.md"
    md_path.write_text(render_markdown(res, judge_model, run_name), encoding="utf-8")
    return md_path
