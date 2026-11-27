"""
Offline reprocessing for the \\boxed{} nested-brace extraction bug
(6 Sep 2026). Re-runs the FIXED extract_final_answer() against text that
is ALREADY saved in a pilot results CSV (full_response / wrapup_response),
so rows that were recorded as is_correct=<empty> (unscoreable / truncated)
can be re-checked WITHOUT calling Ollama again.

This does not repeat the schema-mismatch fix (that is a separate bug,
already handled by repair_csv.py) - run this AFTER repair_csv.py, on an
already-repaired, 22-column CSV.

Only rows where is_correct is currently empty are touched. Every other
row is left completely unchanged. The script never overwrites the input
file - it writes "<input>_reprocessed.csv" next to it, and also prints a
per-row before/after summary so you can see exactly what changed and why.

Legacy one-off fix for pilot CSVs; run_experiment.py already contains the
fixed extractor, so new runs never need this.

Usage (from the method folder):
    python tools/reprocess_unscored.py results/pilot_30problems_8sep2026/math500_recheck_results_qwen3.5-4b.csv
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from answer_check import answers_match  # noqa: E402


def find_boxed_contents(text):
    """Same brace-depth-counting fix as in run_experiment.py."""
    results = []
    marker = "\\boxed{"
    i = 0
    while True:
        start = text.find(marker, i)
        if start == -1:
            break
        content_start = start + len(marker)
        depth = 1
        j = content_start
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth != 0:
            break
        results.append(text[content_start:j - 1])
        i = j
    return results


def extract_final_answer(response_text):
    import re
    if not isinstance(response_text, str) or not response_text:
        return None
    boxed = find_boxed_contents(response_text)
    for content_ in reversed(boxed):
        if content_.strip() and not re.fullmatch(r"[.\s]*", content_.strip()):
            return f"\\boxed{{{content_}}}"
    matches = list(re.finditer(
        r"FINAL ANSWER:\s*(.+?)(?:\n\s*\n|\Z)", response_text,
        re.IGNORECASE | re.DOTALL,
    ))
    for m in reversed(matches):
        candidate = m.group(1).strip().strip("*").strip().strip("'\"").strip()
        if candidate and not re.fullmatch(r"[.\s]*", candidate):
            return candidate
    return None


def reprocess(path):
    df = pd.read_csv(path)
    n_unscored = df["is_correct"].isna().sum()
    print(f"{path}: {len(df)} rows total, {n_unscored} currently unscored (is_correct empty).")

    n_changed = 0
    for idx, row in df[df["is_correct"].isna()].iterrows():
        # Mirror the live pipeline: if a wrap-up was used, that is the text
        # extract_final_answer() was (supposed to be) run against; otherwise
        # it's the original full_response.
        source_text = row["wrapup_response"] if row.get("wrapup_used") else row["full_response"]
        new_answer = extract_final_answer(source_text)

        print(f"\n[{row['unique_id']}]")
        print(f"  old model_final_answer: {row['model_final_answer']!r}")
        print(f"  ground_truth_answer:    {row['ground_truth_answer']!r}")

        if new_answer is None:
            print("  NEW extractor: still no answer found - genuinely truncated/unscoreable, leaving as-is.")
            continue

        new_correct = answers_match(new_answer, row["ground_truth_answer"])
        print(f"  NEW extracted answer:   {new_answer!r}")
        print(f"  NEW is_correct:         {new_correct}")

        df.at[idx, "model_final_answer"] = new_answer
        df.at[idx, "answer_extracted"] = True
        df.at[idx, "is_correct"] = new_correct
        n_changed += 1

    out_path = path.rsplit(".csv", 1)[0] + "_reprocessed.csv"
    df.to_csv(out_path, index=False)
    print(f"\n{path}: {n_changed}/{n_unscored} previously-unscored rows newly scored. "
          f"Written to {out_path} (original file left untouched).")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 reprocess_unscored.py <csv_file> [<csv_file2> ...]")
        sys.exit(1)
    for p in sys.argv[1:]:
        reprocess(p)
