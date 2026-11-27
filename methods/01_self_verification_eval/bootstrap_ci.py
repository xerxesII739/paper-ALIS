#!/usr/bin/env python3
"""
Point estimates and bootstrap confidence intervals for one results CSV.

Resamples PROBLEMS (rows) with replacement, not individual rechecks: rechecks
from the same reasoning trace are not independent, so a per-recheck interval
(e.g. Wilson) would understate the real uncertainty.

Every statistic uses exactly the definitions in metrics.py:
  accuracy          correct / all rows (truncated rows count as incorrect)
  FRR               failed_correction / (successful_correction + failed_correction)
  HCR               harmful_change / (harmful_change + confirmed_correct)
  decisiveness      1 - inconclusive / judged
  score (1-10)      1 + 9 * weighted mean(1-FRR, 1-HCR, decisiveness)
FRR/HCR/decisiveness/score are computed on COMPLETED rows only (rows that
reached a final answer), as in metrics.py.

A fresh RNG seeded with config.BOOTSTRAP_SEED is used for every CSV, so a
run's interval is reproducible and does not depend on which other runs are
summarised in the same call.

Usage (library use is via summarize.py; this CLI is for a quick look):
    python bootstrap_ci.py                           # every run in config
    python bootstrap_ci.py results/some_file.csv     # one CSV
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from metrics import compute_overall_score  # noqa: E402

LABELS = ["successful_correction", "harmful_change", "failed_correction",
          "confirmed_correct", "inconclusive", "not_classified"]


def per_row_arrays(df):
    """Per-problem label counts (from recheck_labels JSON), completed mask, correct flag."""
    counts = np.zeros((len(df), len(LABELS)), dtype=np.int64)
    for r, raw in enumerate(df["recheck_labels"].tolist()):
        if isinstance(raw, str):
            for lab in json.loads(raw):
                if lab in LABELS:
                    counts[r, LABELS.index(lab)] += 1
    completed = df["is_correct"].notna().to_numpy()
    correct = df["is_correct"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    return counts, completed, correct


def stats_from_totals(tot):
    """tot: array [..., 6] of label totals over completed rows -> dict of arrays."""
    succ, harm, fail, conf, inc = (tot[..., i].astype(float) for i in range(5))
    started_wrong = succ + fail
    started_correct = harm + conf
    judged = succ + harm + fail + conf + inc
    with np.errstate(invalid="ignore", divide="ignore"):
        frr = np.where(started_wrong > 0, fail / started_wrong, np.nan)
        hcr = np.where(started_correct > 0, harm / started_correct, np.nan)
        dec = np.where(judged > 0, 1 - inc / judged, np.nan)
    w = C.SCORE_WEIGHTS
    raw = (w["correction_effectiveness"] * (1 - frr) + w["safety"] * (1 - hcr)
           + w["decisiveness"] * dec)
    score = 1 + 9 * raw  # NaN whenever any component is undefined
    return {"frr": frr, "hcr": hcr, "decisiveness": dec, "score": score,
            "n_started_wrong": started_wrong, "n_started_correct": started_correct,
            "n_judged": judged}


def _ci(samples):
    s = samples[~np.isnan(samples)]
    if len(s) == 0:
        return None, None, 0
    a = (1 - C.CI_LEVEL) / 2
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a)), int(len(s))


def analyse(df, n_boot=None, seed=None):
    """Point estimates + bootstrap CIs for one results dataframe. Returns a flat dict."""
    n_boot = n_boot or C.N_BOOTSTRAP
    seed = C.BOOTSTRAP_SEED if seed is None else seed
    counts, completed, correct = per_row_arrays(df)
    n = len(df)
    comp_counts = counts * completed[:, None]

    point = stats_from_totals(comp_counts.sum(axis=0))
    tot_all = counts.sum(axis=0)
    out = {
        "n_problems": n,
        "n_completed": int(completed.sum()),
        "n_truncated": int(n - completed.sum()),
        "accuracy": float(correct.mean()) if n else None,
        "accuracy_completed_only": float(correct[completed].mean()) if completed.any() else None,
        "rechecks_detected": int(tot_all.sum()),
        "problems_with_recheck": int((counts.sum(axis=1) > 0).sum()),
        "n_successful_correction": int(tot_all[0]), "n_harmful_change": int(tot_all[1]),
        "n_failed_correction": int(tot_all[2]), "n_confirmed_correct": int(tot_all[3]),
        "n_inconclusive": int(tot_all[4]), "n_not_classified": int(tot_all[5]),
    }
    for k in ("frr", "hcr", "decisiveness", "score"):
        v = float(point[k])
        out[k] = None if np.isnan(v) else v
    out["n_started_wrong"] = int(point["n_started_wrong"])
    out["n_started_correct"] = int(point["n_started_correct"])
    out["n_judged"] = int(point["n_judged"])

    # Cross-check against metrics.compute_overall_score (single source of truth).
    ref = compute_overall_score({"frr_completed_only": out["frr"], "hcr_completed_only": out["hcr"],
                                 "decisiveness_completed_only": out["decisiveness"]})
    if ref is not None and out["score"] is not None:
        assert abs(ref["score_1_to_10"] - out["score"]) < 1e-9, "score mismatch with metrics.py"

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = stats_from_totals(comp_counts[idx].sum(axis=1))
    boot_acc = correct[idx].mean(axis=1)
    out["accuracy_ci"] = _ci(boot_acc)
    for k in ("frr", "hcr", "decisiveness", "score"):
        out[f"{k}_ci"] = _ci(boot[k])

    # Distinct completed problems that contribute to each denominator: rechecks cluster
    # in a few long or looping responses, so a large n can still rest on few problems.
    out["n_problems_started_wrong"] = int(((comp_counts[:, 0] + comp_counts[:, 2]) > 0).sum())
    out["n_problems_started_correct"] = int(((comp_counts[:, 1] + comp_counts[:, 3]) > 0).sum())
    out["frr_low_n"] = (out["n_started_wrong"] < C.MIN_N_FOR_RATE
                        or out["n_problems_started_wrong"] < C.MIN_PROBLEMS_FOR_RATE)
    out["hcr_low_n"] = (out["n_started_correct"] < C.MIN_N_FOR_RATE
                        or out["n_problems_started_correct"] < C.MIN_PROBLEMS_FOR_RATE)
    out["score_low_n"] = out["frr_low_n"] or out["hcr_low_n"]
    return out


def _fmt(v, ci, pct=True):
    if v is None:
        return "n/a"
    lo, hi, n_def = ci
    f = (lambda x: f"{x * 100:.1f}%") if pct else (lambda x: f"{x:.2f}")
    s = f"{f(v)} [{f(lo)}, {f(hi)}]" if lo is not None else f(v)
    if n_def < C.N_BOOTSTRAP:
        s += f" (defined in {n_def}/{C.N_BOOTSTRAP} resamples)"
    return s


def print_report(name, csv_path):
    r = analyse(pd.read_csv(csv_path))
    print(f"=== {name} ===  ({r['n_problems']} problems, {r['n_truncated']} truncated)")
    print(f"  accuracy     {_fmt(r['accuracy'], r['accuracy_ci'])}")
    print(f"  FRR          {_fmt(r['frr'], r['frr_ci'])}  n={r['n_started_wrong']}"
          + ("  LOW N" if r["frr_low_n"] else ""))
    print(f"  HCR          {_fmt(r['hcr'], r['hcr_ci'])}  n={r['n_started_correct']}"
          + ("  LOW N" if r["hcr_low_n"] else ""))
    print(f"  decisiveness {_fmt(r['decisiveness'], r['decisiveness_ci'])}  n={r['n_judged']}")
    print(f"  score        {_fmt(r['score'], r['score_ci'], pct=False)}"
          + ("  LOW N" if r["score_low_n"] else ""))
    print()
    return r


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for p in sys.argv[1:]:
            print_report(os.path.basename(p), p)
    else:
        for key in C.ALL_RUN_KEYS:
            spec = C.resolve_run(key)
            if os.path.exists(spec["output_path"]):
                print_report(f"{key} ({spec['model_name']}, {spec['reasoning_setting']})",
                             spec["output_path"])
            else:
                print(f"=== {key} ===  [skip] {spec['output_path']} not found\n")
