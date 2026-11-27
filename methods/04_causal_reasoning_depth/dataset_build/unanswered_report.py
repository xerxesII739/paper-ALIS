"""
Builds a shareable report of every item the scorer could not assign an answer
to ("unanswered"), so anyone can see WHAT went wrong and look at the raw model
output -- not just a count in a table.

For each *_results.json in ../results it re-scores with rescore_results.py's
extractor and sorts every unanswered item into one reason:

  error           the API call failed (timeout, server error)
  empty           the model returned nothing (usually: ran out of tokens
                  while "thinking")
  no_choice       the model wrote text but never picked a choice (answered in
                  its own words, only rejected options, said "cannot be
                  determined", or stopped mid-reasoning)

Writes (next to the results):
  unanswered_report.md   per-run counts by reason + a few example tails each
  unanswered_cases.csv   one row per unanswered item, with the full raw
                         output, for filtering/reading in Excel

Usage:
    python unanswered_report.py
"""
import csv
import glob
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_results import RESULTS_DIR, extract_v2, parse_choices

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

EXAMPLES_PER_RUN = 3
TAIL_CHARS = 220


def classify(r):
    if r.get("error"):
        return "error"
    if not (r.get("raw_output") or "").strip():
        return "empty"
    return "no_choice"


def main(results_dir=RESULTS_DIR):
    runs, rows = [], []
    for path in sorted(glob.glob(os.path.join(results_dir, "*_results.json"))):
        with open(path, encoding="utf-8") as f:
            results = json.load(f)
        name = os.path.basename(path).replace("_results.json", "")
        un = []
        for r in results:
            if extract_v2(r.get("raw_output"), parse_choices(r["prompt"])) is None:
                reason = classify(r)
                un.append((reason, r))
                rows.append({
                    "run": name, "source": r["source"], "id": r["id"], "reason": reason,
                    "gold": r["gold"], "error": r.get("error") or "",
                    "raw_output": (r.get("raw_output") or "").replace("\r", ""),
                })
        runs.append((name, len(results), un))

    csv_path = os.path.join(results_dir, "unanswered_cases.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "source", "id", "reason", "gold", "error",
                                          "raw_output"])
        w.writeheader()
        w.writerows(rows)

    lines = ["# Unanswered items report", "",
             "An item is *unanswered* when the scorer finds no choice in the model's output; "
             "it counts as wrong. Reasons: **error** (API call failed), **empty** (nothing "
             "returned, typically token budget used up while thinking), **no_choice** (text "
             "written but no choice picked). Full outputs: `unanswered_cases.csv`.", "",
             "| Run | Items | Unanswered | error | empty | no_choice |",
             "|---|---|---|---|---|---|"]
    for name, n, un in runs:
        c = Counter(reason for reason, _ in un)
        lines.append(f"| {name} | {n} | {len(un)} | {c['error']} | {c['empty']} | "
                     f"{c['no_choice']} |")
    lines.append("")
    for name, n, un in runs:
        if not un:
            continue
        lines += [f"## {name} ({len(un)} unanswered of {n})", ""]
        shown = Counter()
        for reason, r in un:
            if shown[reason] >= EXAMPLES_PER_RUN:
                continue
            shown[reason] += 1
            tail = (r.get("error") or (r.get("raw_output") or ""))[-TAIL_CHARS:]
            tail = " ".join(tail.split())
            lines.append(f"- **{reason}** · {r['source']} #{r['id']} · …{tail}" if tail
                         else f"- **{reason}** · {r['source']} #{r['id']} · (no output)")
        lines.append("")
    md_path = os.path.join(results_dir, "unanswered_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"{'run':36s} {'n':>4s} {'unans':>6s} {'error':>6s} {'empty':>6s} {'no_choice':>10s}")
    for name, n, un in runs:
        c = Counter(reason for reason, _ in un)
        print(f"{name:36s} {n:4d} {len(un):6d} {c['error']:6d} {c['empty']:6d} {c['no_choice']:10d}")
    print(f"\nSaved -> {md_path}\nSaved -> {csv_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=RESULTS_DIR,
                     help="folder holding the *_results.json files (default: ../results)")
    main(ap.parse_args().results_dir)
