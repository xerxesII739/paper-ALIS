"""
Agreement between the judge and two independent human label sets on the fresh
validation sample (60 checks), and between the two human label sets.

  docs/judge_validation_fresh_sample.xlsx               first human label set (+ Key sheet)
  docs/judge_validation_second_annotator_labelled.xlsx  second human label set, same 60 items,
                                                        labelled blind to the first set and the judge

The judge labels are read from the current results CSVs (the GPT-5.4 Nano items come
from its first "high" run, see tools/rejudge.py cmd_validate). Cohen's kappa with a
95% percentile bootstrap over items (2,000 resamples, numpy RandomState(42)).
No API calls. Run from the method folder:

    python tools/human_agreement.py        # prints and writes results/human_agreement.txt
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402

FIRST = os.path.join(C.METHOD_DIR, "docs", "judge_validation_fresh_sample.xlsx")
SECOND = os.path.join(C.METHOD_DIR, "docs", "judge_validation_second_annotator_labelled.xlsx")
OUT = os.path.join(C.RESULTS_DIR, "human_agreement.txt")
N_BOOT, SEED = 2000, 42
LABELS = ["Fixed", "Missed", "Broke", "Confirmed", "Unclear"]
JUDGE = {"successful_correction": "Fixed", "failed_correction": "Missed", "harmful_change": "Broke",
         "confirmed_correct": "Confirmed", "inconclusive": "Unclear"}
VERDICT = {("INCORRECT", "CORRECT"): "Fixed", ("INCORRECT", "INCORRECT"): "Missed",
           ("CORRECT", "INCORRECT"): "Broke", ("CORRECT", "CORRECT"): "Confirmed"}


def human_label(before, after):
    return VERDICT.get((str(before).strip().upper(), str(after).strip().upper()), "Unclear")


def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y)
    po = (x == y).mean()
    pe = sum((x == c).mean() * (y == c).mean() for c in LABELS)
    return po, (po - pe) / (1 - pe) if pe < 1 else np.nan


def judge_labels(key):
    frames, out = {}, []
    for _, r in key.iterrows():
        name = ("ablation_reasoning_effort/math500_recheck_results_gpt-5.4-nano_effort-high-run1.csv"
                if r["model"] == "gpt-5.4-nano" else f"math500_recheck_results_{r['model']}.csv")
        path = os.path.join(C.RESULTS_DIR, name)
        if path not in frames:
            frames[path] = pd.read_csv(path).set_index("unique_id")
        out.append(JUDGE[json.loads(frames[path].loc[r["unique_id"], "recheck_labels"])[int(r["check_idx"])]])
    return out


def main():
    first = pd.read_excel(FIRST, sheet_name="Label")
    key = pd.read_excel(FIRST, sheet_name="Key")
    second = pd.read_excel(SECOND, sheet_name="Label")
    if first["item"].tolist() != second["item"].tolist() or key["item"].tolist() != first["item"].tolist():
        sys.exit("The two workbooks (and the Key sheet) must list the same items in the same order.")
    h1 = [human_label(b, a) for b, a in zip(first["human_before"], first["human_after"])]
    h2 = [human_label(b, a) for b, a in zip(second["human_before"], second["human_after"])]
    judge = judge_labels(key)
    n = len(judge)
    lines = [f"Human agreement on the fresh validation sample ({n} checks); 95% CIs from {N_BOOT} "
             f"bootstrap resamples over items (RandomState({SEED}), percentile).",
             "  judge labels now: " + ", ".join(f"{l} {judge.count(l)}" for l in LABELS)]
    for name, (x, y) in {"judge vs first human set": (judge, h1),
                         "judge vs second human set": (judge, h2),
                         "first vs second human set": (h1, h2)}.items():
        x, y = np.array(x), np.array(y)
        po, k = kappa(x, y)
        rng = np.random.RandomState(SEED)
        boot = [kappa(x[i], y[i]) for i in (rng.randint(0, n, n) for _ in range(N_BOOT))]
        pa = np.percentile([b[0] for b in boot], [2.5, 97.5])
        pk = np.nanpercentile([b[1] for b in boot], [2.5, 97.5])
        lines.append(f"  {name:28s} {int(round(po * n))}/{n} = {100 * po:.1f}% [{100 * pa[0]:.1f}, "
                     f"{100 * pa[1]:.1f}]  kappa {k:.2f} [{pk[0]:.2f}, {pk[1]:.2f}]")
    text = "\n".join(lines)
    print(text)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
