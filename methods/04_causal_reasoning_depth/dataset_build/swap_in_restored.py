"""
Clean "restored" variant: start from a final 88-item set and swap in the restored items (ids in --restore-ids, taken
from the verified pool) for the same number of items in the SAME topic. Everything else stays exactly the same, so a
difference in results comes from the swapped items only. Items swapped out are chosen at random, never from the
questions already labelled "outside" (so the outside share can only go up).

Usage:
    python swap_in_restored.py --base E.json --verified E.verified.json --restore-ids E.restore_ids.txt \
        --labels answer_in_context_ours_final.json --labels-key ours-E --out E.clean_restored.json
"""
import argparse
import collections
import json
import random

from finalise_paperstyle import load_drop_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--verified", required=True)
    ap.add_argument("--restore-ids", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--labels-key", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    base = json.load(open(args.base, encoding="utf-8"))
    pool = {x["id"]: x for x in json.load(open(args.verified, encoding="utf-8"))}
    restore = [pool[i] for i in sorted(load_drop_ids(args.restore_ids))]
    outside = {k for k, v in json.load(open(args.labels, encoding="utf-8"))[args.labels_key]["per_item"].items() if v == "outside"}
    rng = random.Random(args.seed)

    in_base = {x["context"] for x in base}
    restore = [x for x in restore if x["context"] not in in_base]
    by_topic = collections.defaultdict(list)
    for x in restore:
        by_topic[x["topic"]].append(x)

    removed = []
    for t, new in by_topic.items():
        cands = [x for x in base if x["topic"] == t and str(x["id"]) not in outside]
        removed += rng.sample(cands, len(new))
    drop_ctx = {x["context"] for x in removed}
    out = [x for x in base if x["context"] not in drop_ctx] + [dict(x) for x in restore]
    rng.shuffle(out)
    for i, x in enumerate(out, 1):
        x["id"] = i
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"{len(out)} items: kept {len(base) - len(removed)} from base, swapped in {len(restore)} restored "
          f"(topics: {dict(collections.Counter(x['topic'] for x in out))})")
    print("answer positions:", dict(sorted(collections.Counter(x["answer"] for x in out).items())))


if __name__ == "__main__":
    main()
