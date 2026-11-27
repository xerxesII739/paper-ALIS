"""
Final topic-balance guarantee: run AFTER verify_qa.py. Verify's Check 1 can
discard items at different rates per topic (e.g. Politics claims might fail
faithfulness/soundness more often than Science claims), so the per-topic
counts generate_qa_causalprobe_e.py originally hit exactly can drift apart
by the time Verify is done. This script trims every topic down to the SAME count (the
smallest surviving topic, or an explicit --target), so the final dataset is
provably balanced, not just "close." Also re-applies position balancing
per-topic after trimming, since removing items could otherwise disturb the
25/25/25/25-style split.

Usage:
    python rebalance_topics.py --in ../benchmarks/CausalProbe2026/CausalProbe2026-E.verified.json \
        --out ../benchmarks/CausalProbe2026/CausalProbe2026-E.json
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict

try:  # Windows terminals default to cp1252, which can't print many article titles
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from qa_common import balanced_position_pool, assign_answer_position


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=None,
                     help="Items per topic in the final set. Default: the smallest surviving topic's count.")
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        items = json.load(f)

    by_topic = defaultdict(list)
    for item in items:
        by_topic[item.get("topic", "Unknown")].append(item)

    counts_before = {t: len(v) for t, v in by_topic.items()}
    print("Per-topic counts before rebalancing:")
    for t, c in sorted(counts_before.items()):
        print(f"  {t}: {c}")

    target = args.target or min(counts_before.values())
    print(f"\nTarget per topic: {target}")
    for t, c in sorted(counts_before.items()):
        if c < target:
            print(f"  [warn] {t} only has {c} < target {target} -- keeping all {c}, "
                  f"final set will be imbalanced for this topic unless you rerun "
                  f"generate_qa.py/verify_qa.py with more source articles for it.")

    rng = random.Random(args.seed)
    final_items = []
    counts_after = {}
    for topic, topic_items in sorted(by_topic.items()):
        rng.shuffle(topic_items)
        trimmed = topic_items[:target]
        position_pool = balanced_position_pool(len(trimmed), rng)
        for i, item in enumerate(trimmed):
            assign_answer_position(item, position_pool[i], rng)
        final_items.extend(trimmed)
        counts_after[topic] = len(trimmed)

    rng.shuffle(final_items)  # don't leave items grouped/ordered by topic in the file
    for i, item in enumerate(final_items, 1):
        item["id"] = i

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(final_items, f, indent=2, ensure_ascii=False)

    print(f"\nPer-topic counts after rebalancing:")
    for t, c in sorted(counts_after.items()):
        print(f"  {t}: {c}")

    answer_dist = Counter(item["answer"] for item in final_items)
    print(f"\nAnswer-position distribution across final {len(final_items)} items:")
    for pos in (1, 2, 3, 4):
        print(f"  answer={pos}: {answer_dist.get(pos, 0)}")

    print(f"\nSaved {len(final_items)} balanced items to {args.out}")


if __name__ == "__main__":
    main()
