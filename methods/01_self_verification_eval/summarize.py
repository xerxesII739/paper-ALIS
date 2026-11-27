#!/usr/bin/env python3
"""
Build every summary artefact from the results CSVs. No model or judge calls.

Reads every run defined in config.py (main roster + reasoning-effort
ablation) whose CSV exists, computes point estimates and bootstrap CIs
(bootstrap_ci.analyse), and writes:

  results/summary_main.csv        one row per main-roster model (wide)
  results/summary_ablation.csv    one row per ablation run, incl. each closed model's main-table run
  results/summary_sampling.csv    one row per sampled re-run of the thinking models
  results/team_summary.csv        long format for cross-method aggregation
  results/summary.json            everything above, plus run settings
  results/summary_report.md       human-readable tables
and refreshes the block between the RESULTS markers in README.md, so the
README tables are always generated, never typed by hand.

Usage:
    python summarize.py
"""
import datetime as dt
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from bootstrap_ci import analyse  # noqa: E402

RATE_METRICS = ["accuracy", "frr", "hcr", "decisiveness"]


def _row(spec, r):
    row = {
        "method": C.METHOD_NAME,
        "run_key": spec["run_key"],
        "model": spec["model_name"],
        "backend": spec["backend"],
        "reasoning_setting": spec["reasoning_setting"],
        "group": spec["group"],
    }
    for k in ("n_problems", "n_completed", "n_truncated", "rechecks_detected",
              "problems_with_recheck", "n_successful_correction", "n_harmful_change",
              "n_failed_correction", "n_confirmed_correct", "n_inconclusive",
              "n_not_classified", "n_started_wrong", "n_started_correct", "n_judged",
              "n_problems_started_wrong", "n_problems_started_correct"):
        row[k] = r[k]
    row["accuracy_completed_only"] = r["accuracy_completed_only"]
    for k in RATE_METRICS + ["score"]:
        lo, hi, n_def = r[f"{k}_ci"]
        row[k] = r[k]
        row[f"{k}_ci_low"] = lo
        row[f"{k}_ci_high"] = hi
        row[f"{k}_resamples_defined"] = n_def
    row["correction_effectiveness"] = None if r["frr"] is None else 1 - r["frr"]
    row["safety"] = None if r["hcr"] is None else 1 - r["hcr"]
    row["score_0_1"] = None if r["score"] is None else (r["score"] - 1) / 9
    row["frr_low_n"] = r["frr_low_n"]
    row["hcr_low_n"] = r["hcr_low_n"]
    row["score_low_n"] = r["score_low_n"]
    return row


def _team_long(rows):
    """One row per (model, metric). Columns are shared across the team's methods."""
    out = []
    for row in rows:
        base = {"method": row["method"], "model": row["model"], "setting": row["reasoning_setting"],
                "group": row["group"], "n_problems": row["n_problems"]}
        spec = [("accuracy", "n_problems", None),
                ("frr", "n_started_wrong", "frr_low_n"),
                ("hcr", "n_started_correct", "hcr_low_n"),
                ("decisiveness", "n_judged", None),
                ("score", "n_started_wrong", "score_low_n")]
        for metric, n_col, flag in spec:
            out.append({**base, "metric": metric, "value": row[metric],
                        "ci_low": row[f"{metric}_ci_low"], "ci_high": row[f"{metric}_ci_high"],
                        "n": row[n_col],
                        "reliable": (row[metric] is not None) and not (flag and row[flag])})
        out.append({**base, "metric": "score_0_1", "value": row["score_0_1"],
                    "ci_low": None if row["score_ci_low"] is None else (row["score_ci_low"] - 1) / 9,
                    "ci_high": None if row["score_ci_high"] is None else (row["score_ci_high"] - 1) / 9,
                    "n": row["n_started_wrong"],
                    "reliable": row["score_0_1"] is not None and not row["score_low_n"]})
    return out


def _pct(v, lo=None, hi=None):
    if v is None or pd.isna(v):
        return "n/a"
    s = f"{v * 100:.1f}%"
    if lo is not None and not pd.isna(lo):
        s += f" [{lo * 100:.1f}, {hi * 100:.1f}]"
    return s


def _score(v, lo, hi):
    if v is None or pd.isna(v):
        return "n/a"
    return f"{v:.2f} [{lo:.2f}, {hi:.2f}]" if lo is not None and not pd.isna(lo) else f"{v:.2f}"


def _md_table(rows, title):
    lines = [f"### {title}", "",
             "| model | setting | problems | accuracy [95% CI] | rechecks (problems with ≥1) "
             "| FRR [95% CI] (n, problems) | HCR [95% CI] (n, problems) | decisiveness [95% CI] | score 1-10 [95% CI] |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        nw = f" (n={r['n_started_wrong']}, {r['n_problems_started_wrong']} problems)"
        nc = f" (n={r['n_started_correct']}, {r['n_problems_started_correct']} problems)"
        frr = _pct(r["frr"], r["frr_ci_low"], r["frr_ci_high"]) + nw + (" †" if r["frr_low_n"] else "")
        hcr = _pct(r["hcr"], r["hcr_ci_low"], r["hcr_ci_high"]) + nc + (" †" if r["hcr_low_n"] else "")
        score = _score(r["score"], r["score_ci_low"], r["score_ci_high"]) + (" †" if r["score_low_n"] else "")
        trunc = f" ({r['n_truncated']} trunc.)" if r["n_truncated"] else ""
        lines.append(
            f"| {r['model']} | {r['reasoning_setting']} | {r['n_problems']}{trunc} "
            f"| {_pct(r['accuracy'], r['accuracy_ci_low'], r['accuracy_ci_high'])} "
            f"| {r['rechecks_detected']} ({r['problems_with_recheck']}) | {frr} | {hcr} "
            f"| {_pct(r['decisiveness'], r['decisiveness_ci_low'], r['decisiveness_ci_high'])} "
            f"| {score} |")
    lines += ["", f"† fewer than {C.MIN_N_FOR_RATE} rechecks, or rechecks from fewer than "
              f"{C.MIN_PROBLEMS_FOR_RATE} problems, in the denominator: point estimate not "
              "interpretable, report as n/a.", ""]
    return "\n".join(lines)


def main():
    main_rows, abl_rows, smp_rows, settings = [], [], [], {}
    for key in C.ALL_RUN_KEYS:
        spec = C.resolve_run(key)
        if not os.path.exists(spec["output_path"]):
            print(f"[skip] {key}: {os.path.relpath(spec['output_path'], C.METHOD_DIR)} not found")
            continue
        print(f"analysing {key} ...")
        r = analyse(pd.read_csv(spec["output_path"]))
        row = _row(spec, r)
        settings[key] = {k: spec[k] for k in ("model_name", "backend", "reasoning_setting",
                                              "group", "output_csv")}
        {"main": main_rows, "ablation": abl_rows, "sampling": smp_rows}[spec["group"]].append(row)

    # Sorted by score; rows whose score rests on fewer than MIN_N_FOR_RATE rechecks go last.
    main_rows.sort(key=lambda x: (x["score"] is None or bool(x["score_low_n"]), -(x["score"] or 0)))

    # Ablation table includes each closed model's main-table run (GPT none, Gemini minimal) as the baseline point.
    ablation_bases = {C.ABLATION_RUNS[k]["base"] for k in C.ABLATION_RUNS}
    order = {"none": 0, "minimal": 1, "low": 2, "medium": 3, "high": 4}

    def _level(r):
        s = r["reasoning_setting"].split(",")[0].split("=")[-1]
        return order.get(s, 9)

    abl_full = [dict(r, group="ablation_baseline") for r in main_rows
                if r["run_key"] in ablation_bases] + abl_rows
    abl_full.sort(key=lambda r: (r["model"], _level(r)))

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    pd.DataFrame(main_rows).round(6).to_csv(os.path.join(C.RESULTS_DIR, "summary_main.csv"), index=False)
    pd.DataFrame(abl_full).round(6).to_csv(os.path.join(C.RESULTS_DIR, "summary_ablation.csv"), index=False)
    if smp_rows:
        pd.DataFrame(smp_rows).round(6).to_csv(os.path.join(C.RESULTS_DIR, "summary_sampling.csv"),
                                               index=False)
    pd.DataFrame(_team_long(main_rows + abl_rows)).round(6).to_csv(
        os.path.join(C.RESULTS_DIR, "team_summary.csv"), index=False)

    meta = {
        "method": C.METHOD_NAME,
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "dataset": "HuggingFaceH4/MATH-500 (test)",
        "sample_size": C.SAMPLE_SIZE,
        "judge_model": C.JUDGE_MODEL,
        "bootstrap": {"n_resamples": C.N_BOOTSTRAP, "seed": C.BOOTSTRAP_SEED,
                      "ci_level": C.CI_LEVEL, "unit": "problem"},
        "min_n_for_rate": C.MIN_N_FOR_RATE,
        "min_problems_for_rate": C.MIN_PROBLEMS_FOR_RATE,
        "score_weights": C.SCORE_WEIGHTS,
        "runs": settings,
        "main": main_rows,
        "ablation": abl_full,
        "sampling": smp_rows,
    }
    with open(os.path.join(C.RESULTS_DIR, "summary.json"), "w") as f:
        json.dump(meta, f, indent=2, default=lambda o: None if pd.isna(o) else o)

    md = ["# Self-verification eval: results summary", "",
          f"Generated by `summarize.py` on {meta['generated']}. Do not edit by hand; "
          "re-run `python summarize.py` (or `python run_all.py`) instead.", "",
          f"MATH500 test set, {C.SAMPLE_SIZE} problems per run, judge `{C.JUDGE_MODEL}`. "
          f"95% CIs from {C.N_BOOTSTRAP} bootstrap resamples of problems (seed {C.BOOTSTRAP_SEED}). "
          "Accuracy counts truncated rows as incorrect; FRR, HCR, decisiveness and score use "
          "completed rows only.", ""]
    if main_rows:
        md.append(_md_table(main_rows, "Main comparison (sorted by score, † rows last)"))
    if abl_full:
        md.append(_md_table(abl_full, "Reasoning-effort ablation (closed models)"))
    if smp_rows:
        md.append(_md_table(smp_rows, "Sampling re-run of the thinking models (sensitivity analysis)"))
    with open(os.path.join(C.RESULTS_DIR, "summary_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    readme = os.path.join(C.METHOD_DIR, "README.md")
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if os.path.exists(readme):
        text = open(readme, encoding="utf-8").read()
        if start in text and end in text:
            block = "\n".join(md[4:])  # without title and timestamp, so the README only changes when results do
            text = text[:text.index(start) + len(start)] + "\n" + block + "\n" + text[text.index(end):]
            with open(readme, "w", encoding="utf-8") as f:
                f.write(text)
            print("Updated results tables in README.md")

    print(f"\nWrote summary_main.csv, summary_ablation.csv, team_summary.csv, summary.json, "
          f"summary_report.md to {C.RESULTS_DIR}")
    return main_rows, abl_full


if __name__ == "__main__":
    main()
