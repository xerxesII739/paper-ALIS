"""
Apply a manual drop list to the verified dataset. Lets you review items
(especially anything Verify flagged with verify_check1="flagged"/"error")
and just jot down IDs to remove in a plain text file, instead of hand-editing
the big JSON array directly.

Drop-list file format: one item ID per line. Blank lines and lines starting
with # are ignored. A trailing comment after the ID is fine too, e.g.:

    42   # bad distractor, choice_3 also arguably correct
    17
    # dropping this one, question doesn't match context
    103

Usage:
    python apply_drops.py --in ../benchmarks/CausalProbe2026/CausalProbe2026-E.verified.json \
        --drop-ids drop_ids.txt \
        --out ../benchmarks/CausalProbe2026/CausalProbe2026-E.dropped.json
"""
import argparse
import json
import sys

try:  # Windows terminals default to cp1252, which can't print many article titles
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load_drop_ids(path):
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            try:
                ids.add(int(line))
            except ValueError:
                print(f"[warn] couldn't parse ID from line: {line!r}", file=sys.stderr)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True)
    ap.add_argument("--drop-ids", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        items = json.load(f)
    drop_ids = load_drop_ids(args.drop_ids)

    kept = [item for item in items if item.get("id") not in drop_ids]
    dropped_ids_found = {item["id"] for item in items if item.get("id") in drop_ids}
    missing = drop_ids - dropped_ids_found

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(kept, f, indent=2, ensure_ascii=False)

    print(f"Loaded {len(items)} items, {len(drop_ids)} IDs listed to drop.")
    print(f"Dropped {len(dropped_ids_found)} items, kept {len(kept)}. Saved to {args.out}")
    if missing:
        print(f"[warn] {len(missing)} ID(s) in the drop list were not found in the dataset: "
              f"{sorted(missing)}", file=sys.stderr)


if __name__ == "__main__":
    main()
