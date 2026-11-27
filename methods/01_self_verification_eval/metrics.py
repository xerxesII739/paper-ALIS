"""
Detailed metric report for ONE results CSV (no bootstrap).

Usage:
    python metrics.py results/math500_recheck_results_qwen3.5-4b.csv

For every run at once, with problem-level bootstrap CIs and low-n flags, use
summarize.py (or run_all.py). bootstrap_ci.py checks that its score equals
compute_overall_score() below for every run.

Each recheck carries one of five labels (recheck_labels, set by the external
judge in run_experiment.py / tools/rejudge.py): successful_correction,
harmful_change, failed_correction, confirmed_correct, inconclusive
(not_classified only appears if config.MAX_RECHECKS_PER_PROBLEM caps judging).

  FRR  = failed_correction / (successful_correction + failed_correction)
  HCR  = harmful_change / (harmful_change + confirmed_correct)
  decisiveness = 1 - inconclusive / judged
  score = 1 + 9 * weighted mean of (1 - FRR, 1 - HCR, decisiveness)

FRR/HCR are printed from all rechecks and from completed rows only (rows with a
final answer, including forced wrap-up answers); the published tables use the
completed-only figures. Accuracy counts truncated rows (no answer) as incorrect;
a finished-only accuracy is printed on a separate line.
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402


def _label_counts(df):
    n_succ = n_harm = n_fail = n_conf = n_inc = n_not_classified = 0
    for _, row in df.iterrows():
        if pd.isna(row.get("recheck_labels")):
            continue
        for label in json.loads(row["recheck_labels"]):
            if label == "successful_correction":
                n_succ += 1
            elif label == "harmful_change":
                n_harm += 1
            elif label == "failed_correction":
                n_fail += 1
            elif label == "confirmed_correct":
                n_conf += 1
            elif label == "inconclusive":
                n_inc += 1
            elif label == "not_classified":
                n_not_classified += 1
    return n_succ, n_harm, n_fail, n_conf, n_inc, n_not_classified


def _frr_hcr(n_succ, n_harm, n_fail, n_conf):
    started_wrong = n_succ + n_fail
    frr = n_fail / started_wrong if started_wrong else None
    started_correct = n_harm + n_conf
    hcr = n_harm / started_correct if started_correct else None
    return frr, started_wrong, hcr, started_correct


def _print_frr_hcr(label, n_succ, n_harm, n_fail, n_conf):
    frr, started_wrong, hcr, started_correct = _frr_hcr(n_succ, n_harm, n_fail, n_conf)
    frr_str = f"{frr * 100:.1f}%" if frr is not None else "n/a"
    hcr_str = f"{hcr * 100:.1f}%" if hcr is not None else "n/a"
    print(f"  [{label}] FRR (of {started_wrong} rechecks starting wrong): {frr_str}")
    print(f"  [{label}] HCR (of {started_correct} rechecks starting correct): {hcr_str}")
    return frr, hcr


def compute_metrics(csv_path):
    df = pd.read_csv(csv_path)

    n_succ, n_harm, n_fail, n_conf, n_inc, n_not_classified = _label_counts(df)
    total = n_succ + n_harm + n_fail + n_conf + n_inc + n_not_classified
    analyzable = total - n_inc - n_not_classified

    print(f"Rows: {len(df)}")
    has_is_correct = "is_correct" in df.columns
    n_truncated = 0
    if has_is_correct:
        n_truncated = int(df["is_correct"].isna().sum())
        n_finished = len(df) - n_truncated
        n_wrapup_used = int(df["wrapup_used"].sum()) if "wrapup_used" in df.columns else None
        if n_truncated > 0:
            print(f"Still truncated / no scoreable answer even after any wrap-up: "
                  f"{n_truncated}/{len(df)} ({100 * n_truncated / len(df):.1f}%)")
        if n_wrapup_used:
            print(f"Rows where the forced wrap-up answer was needed (v5, 6 Sep 2026): "
                  f"{n_wrapup_used}/{len(df)}")
        # HEADLINE accuracy: truncated counts as a failure (0), not excluded -
        # a response that never answers is a real failure for the task, not a
        # non-event. See v5 docstring note above.
        if len(df) > 0:
            correct_or_truncated_as_wrong = df["is_correct"].astype("boolean").fillna(False).mean()
            print(f"Overall accuracy (truncated counted as INCORRECT, of all {len(df)} rows): "
                  f"{correct_or_truncated_as_wrong * 100:.1f}%")
        if n_finished > 0:
            print(f"  (for comparison, of just the {n_finished} that reached a final answer: "
                  f"{df['is_correct'].mean() * 100:.1f}%)")
    print(f"Total rechecks detected: {total} (inconclusive: {n_inc}, "
          f"not_classified due to cap: {n_not_classified})")

    if analyzable > 0:
        print(f"\nOf {analyzable} analyzable rechecks:")
        print(f"  Corrective (successful_correction): {n_succ} ({100 * n_succ / analyzable:.1f}%)")
        print(f"  Confirmatory (harmful+failed+confirmed): {n_harm + n_fail + n_conf} "
              f"({100 * (n_harm + n_fail + n_conf) / analyzable:.1f}%)")

    print("\nFRR/HCR, ALL rechecks vs COMPLETED-ONLY (rows that reached a final answer):")
    frr_all, hcr_all = _print_frr_hcr("all", n_succ, n_harm, n_fail, n_conf)

    frr_completed = hcr_completed = decisiveness_completed = None
    n_inc_completed = n_judged_completed = None
    if has_is_correct:
        completed_df = df[df["is_correct"].notna()]
        n_succ_c, n_harm_c, n_fail_c, n_conf_c, n_inc_c, n_not_c = _label_counts(completed_df)
        frr_completed, hcr_completed = _print_frr_hcr(
            "completed-only", n_succ_c, n_harm_c, n_fail_c, n_conf_c)
        print(f"  (completed-only is based on {len(completed_df)}/{len(df)} rows - treat as "
              f"indicative only until that count is large enough to trust on its own)")
        # judged = actually sent to classify_recheck(), i.e. excludes
        # not_classified (never sent at all due to MAX_RECHECKS_PER_PROBLEM
        # cap) - see compute_overall_score() below for why this split matters.
        n_judged_completed = n_succ_c + n_harm_c + n_fail_c + n_conf_c + n_inc_c
        n_inc_completed = n_inc_c
        if n_judged_completed > 0:
            decisiveness_completed = 1 - (n_inc_c / n_judged_completed)

    return {
        "n_successful_correction": n_succ, "n_harmful_change": n_harm,
        "n_failed_correction": n_fail, "n_confirmed_correct": n_conf,
        "n_inconclusive": n_inc, "n_not_classified": n_not_classified,
        "frr_all": frr_all, "hcr_all": hcr_all,
        "frr_completed_only": frr_completed, "hcr_completed_only": hcr_completed,
        "n_inconclusive_completed_only": n_inc_completed,
        "n_judged_completed_only": n_judged_completed,
        "decisiveness_completed_only": decisiveness_completed,
        "n_truncated": n_truncated,
    }


def compute_overall_score(metrics):
    """
    The self-verification method score, 1-10, for one model on one results CSV
    (specific to this method, not an overall project score).

    Three components in [0, 1], on the completed-only subset (rows with a final
    answer, including forced wrap-up answers):
      - correction_effectiveness = 1 - FRR
      - safety = 1 - HCR
      - decisiveness = 1 - inconclusive / judged (not_classified excluded)
    raw = weighted mean with config.SCORE_WEIGHTS (equal weights,
    final); score = 1 + 9 * raw. The labels behind it come from the judge
    validated in README "Known limitations", so FRR and HCR are indicative.

    Returns None if any component is undefined.
    """
    frr_c = metrics.get("frr_completed_only")
    hcr_c = metrics.get("hcr_completed_only")
    dec_c = metrics.get("decisiveness_completed_only")
    if frr_c is None or hcr_c is None or dec_c is None:
        return None
    correction_effectiveness = 1 - frr_c
    safety = 1 - hcr_c
    decisiveness = dec_c
    w = C.SCORE_WEIGHTS
    raw = (w["correction_effectiveness"] * correction_effectiveness
           + w["safety"] * safety + w["decisiveness"] * decisiveness)
    score = 1 + raw * 9
    return {
        "correction_effectiveness": correction_effectiveness,
        "safety": safety,
        "decisiveness": decisiveness,
        "raw": raw,
        "score_1_to_10": score,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python metrics.py <results_csv>")
        sys.exit(1)
    m = compute_metrics(sys.argv[1])
    score = compute_overall_score(m)
    print()
    if score is not None:
        print(f"Overall self-verification score (completed-only, "
              f"equal-weighted): {score['score_1_to_10']:.2f} / 10")
        print(f"  correction_effectiveness={score['correction_effectiveness']*100:.1f}%  "
              f"safety={score['safety']*100:.1f}%  "
              f"decisiveness={score['decisiveness']*100:.1f}%")
    else:
        print("Overall self-verification score: n/a (not enough completed-only data yet)")
