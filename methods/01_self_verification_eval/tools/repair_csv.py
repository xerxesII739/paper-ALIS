"""
One-time repair for CSVs corrupted by the 6 Sep 2026 schema-mismatch bug:
old rows (20 columns, before wrapup_used/wrapup_response existed) mixed
with new rows (22 columns, after the wrapup fix) under a stale 20-column
header. This rewrites the file with one consistent 22-column header,
backfilling wrapup_used=False / wrapup_response="" on old rows.

Legacy one-off fix for pilot CSVs; run_experiment.py now migrates headers
automatically (append_result_to_csv), so new runs never need this.

Usage (from the method folder):
    python tools/repair_csv.py <results_csv> [<results_csv> ...]
"""
import csv
import sys

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

NEW_HEADER = [
    "unique_id", "subject", "level", "problem", "ground_truth_answer",
    "model_final_answer", "answer_extracted", "is_correct",
    "wrapup_used", "wrapup_response", "full_response", "num_rechecks",
    "recheck_labels", "num_successful_correction", "num_harmful_change",
    "num_failed_correction", "num_confirmed_correct", "num_inconclusive",
    "num_not_classified", "num_corrective", "num_confirmatory", "response_time_sec",
]


def repair(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    header, data_rows = rows[0], rows[1:]
    print(f"{path}: old header had {len(header)} columns; {len(data_rows)} raw data rows read.")

    fixed = []
    for i, row in enumerate(data_rows):
        if len(row) == 22:
            fixed.append(row)
        elif len(row) == 20:
            fixed.append(row[:8] + ["False", ""] + row[8:])
        else:
            print(f"  !! row {i}: unexpected {len(row)} columns -- first cell: {row[0]!r} (left out, check manually)")

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(NEW_HEADER)
        w.writerows(fixed)

    print(f"{path}: repaired, {len(fixed)} rows written, all with {len(NEW_HEADER)} columns.\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 repair_csv.py <csv_file> [<csv_file2> ...]")
        sys.exit(1)
    for path in sys.argv[1:]:
        repair(path)
