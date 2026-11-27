"""
Stage 5 of the paper-style pipeline: apply the drops and balance the set to a fixed total.

Drops: (1) items where BOTH checkers disagreed with the key (verify_check2 == "both_disagree"), unless
--no-auto-drop; (2) ids listed in --drop-ids (the manual read; lines "id  # reason", like apply_drops.py).

Balance: target total (default 88) split over the 8 topics as evenly as possible (11 each). A topic with fewer
survivors than its share (Health may be short) keeps all it has, and the shortfall is filled one item at a time
from the topics with the most surplus. Warns if a topic ends below --floor (default 8). Answer positions are
re-balanced per topic exactly as rebalance_topics.py does; ids are renumbered.

Usage:
    python finalise_paperstyle.py --in ../benchmarks/CausalProbe2026-PaperStyle-E2/v3full/E.verified.json \
        --drop-ids ../benchmarks/CausalProbe2026-PaperStyle-E2/v3full/E.drop_ids.txt \
        --out ../benchmarks/CausalProbe2026-PaperStyle-E2/v3full/E.json
"""
import argparse
import collections
import json
import os
import random
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from qa_common import balanced_position_pool, assign_answer_position
from paperstyle_common import TOPICS


def load_drop_ids(path):
    ids = set()
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if line.isdigit():
                    ids.add(int(line))
    return ids


def quotas(counts, total):
    """Even split of `total` over the topics; short topics keep all they have, others fill the gap."""
    n = len(TOPICS)
    base = total // n
    q = {t: min(counts.get(t, 0), base) for t in TOPICS}
    left = total - sum(q.values())
    while left > 0:
        room = [t for t in TOPICS if counts.get(t, 0) > q[t]]
        if not room:
            break
        t = max(room, key=lambda x: counts[x] - q[x])
        q[t] += 1
        left -= 1
    return q


def is_longest(item):
    """Same definition as dataset_stats.py: the correct choice is the single longest choice."""
    lens = [len(str(item[f"choice_{i}"])) for i in range(1, 5)]
    a = item["answer"] - 1
    return lens[a] == max(lens) and lens.count(max(lens)) == 1


def pick_with_length_target(lst, n, share, rng):
    """Choose n items from lst so that about `share` of them have the correct choice as the longest.
    Falls back to whatever is available if one group is too small."""
    longs = [x for x in lst if is_longest(x)]
    others = [x for x in lst if not is_longest(x)]
    n_long = min(len(longs), round(share * n))
    n_other = n - n_long
    if n_other > len(others):
        n_other = len(others)
        n_long = min(len(longs), n - n_other)
    return rng.sample(longs, n_long) + rng.sample(others, n_other)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-ids", default=None)
    ap.add_argument("--no-auto-drop", action="store_true")
    ap.add_argument("--total", type=int, default=88)
    ap.add_argument("--floor", type=int, default=8)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--target-longest-share", type=float, default=None,
                    help="optional: choose the items so about this share have the correct choice as the longest "
                         "(e.g. 0.35); default off = random choice among the survivors")
    ap.add_argument("--prefer-ids", default=None,
                    help="optional file of ids (same format as the drop-ids file) that must go into the final set "
                         "first; they are removed from the drop list. Default off.")
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        items = json.load(f)
    prefer = load_drop_ids(args.prefer_ids)
    manual = load_drop_ids(args.drop_ids) - prefer
    auto = set() if args.no_auto_drop else {x["id"] for x in items if x.get("verify_check2") == "both_disagree"}
    kept = [x for x in items if x["id"] not in manual and x["id"] not in auto]
    print(f"{len(items)} items; dropped {len(manual & {x['id'] for x in items})} manual + {len(auto)} auto "
          f"(both checkers disagree) -> {len(kept)} left", flush=True)

    by_topic = collections.defaultdict(list)
    for x in kept:
        by_topic[x["topic"]].append(x)
    counts = {t: len(by_topic.get(t, [])) for t in TOPICS}
    print("survivors per topic:", counts, flush=True)
    q = quotas(counts, args.total)
    rng = random.Random(args.seed)
    final = []
    for t in TOPICS:
        lst = by_topic.get(t, [])
        rng.shuffle(lst)
        if prefer:
            # items in --prefer-ids go in first; the rest of the quota is filled as usual
            pref = [x for x in lst if x["id"] in prefer][:q[t]]
            rest = [x for x in lst if x["id"] not in prefer]
            need = q[t] - len(pref)
            if args.target_longest_share is None:
                chosen = pref + rest[:need]
            else:
                want_long = max(0, round(args.target_longest_share * q[t]) - sum(is_longest(x) for x in pref))
                chosen = pref + (pick_with_length_target(rest, need, want_long / need, rng) if need else [])
        elif args.target_longest_share is None:
            chosen = lst[:q[t]]
        else:
            chosen = pick_with_length_target(lst, q[t], args.target_longest_share, rng)
        pool = balanced_position_pool(len(chosen), rng)
        for i, it in enumerate(chosen):
            assign_answer_position(it, pool[i], rng)
        final += chosen
    rng.shuffle(final)
    for i, it in enumerate(final, 1):
        it["id"] = i
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    print("final per topic:", {t: q[t] for t in TOPICS}, f"| total {len(final)}", flush=True)
    print("answer positions:", dict(sorted(collections.Counter(x["answer"] for x in final).items())), flush=True)
    low = [t for t in TOPICS if q[t] < args.floor]
    if low or len(final) < args.total:
        print(f"[warn] topics below the floor of {args.floor}: {low}; total {len(final)} of {args.total}",
              flush=True)


if __name__ == "__main__":
    main()
