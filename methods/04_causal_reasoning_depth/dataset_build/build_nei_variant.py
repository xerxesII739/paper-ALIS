"""
Build the "not enough information" (NEI) variant of a 4-choice dataset: a fifth choice, "Not enough information",
is inserted into every question. Nothing else changes (the four original choices keep their order and wording).

The NEI choice goes in a random slot, balanced so each of the five slots gets about the same number of items; the
answer number is remapped so the key stays the same choice. Added fields: nei_pos (1-5), answer_original (the old
1-4 key), answer (the new 1-5 key of the original right choice).

Usage:
    python build_nei_variant.py --in ../benchmarks/CausalProbe2024_sample/CausalProbe2024-H.sample88.json \
        --out ../benchmarks/CausalProbe2024_sample_NEI/CausalProbe2024-H.sample88.nei.json
"""
import argparse
import json
import os
import random

NEI_TEXT = "Not enough information"


def build(items, seed):
    rng = random.Random(seed)
    n = len(items)
    positions = [i % 5 + 1 for i in range(n)]
    rng.shuffle(positions)
    out = []
    for it, pos in zip(items, positions):
        old = [it[f"choice_{i}"] for i in range(1, 5)]
        new = old[:pos - 1] + [NEI_TEXT] + old[pos - 1:]
        x = dict(it)
        for i, c in enumerate(new, 1):
            x[f"choice_{i}"] = c
        x["answer_original"] = int(it["answer"])
        x["answer"] = int(it["answer"]) + (1 if int(it["answer"]) >= pos else 0)
        x["nei_pos"] = pos
        assert new[x["answer"] - 1] == old[int(it["answer_original"] if "answer_original" in it else it["answer"]) - 1]
        out.append(x)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    with open(args.input, encoding="utf-8") as f:
        items = json.load(f)
    out = build(items, args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    from collections import Counter
    print(f"{len(out)} items -> {args.out}")
    print("NEI slot counts:", dict(sorted(Counter(x["nei_pos"] for x in out).items())))
    print("answer slot counts:", dict(sorted(Counter(x["answer"] for x in out).items())))


if __name__ == "__main__":
    main()
