"""
Shortcut check for a multiple-choice dataset (context, question, choice_1..4, answer).

For each dataset it reports how often a model could pick the right choice WITHOUT
reasoning, using two shortcuts (random guessing = 25% for both):
  - the correct choice is the LONGEST choice
  - the correct choice has the HIGHEST word overlap with the paragraph
plus the average share of each choice's words that appear in the paragraph.
A strong gap (correct >> wrong) means the item can be solved by word matching.

Usage:
    python dataset_stats.py \
        E=../benchmarks/CausalProbe2026/CausalProbe2026-E.json \
        H=../benchmarks/CausalProbe2026/CausalProbe2026-H.json \
        H-rewritten=../benchmarks/CausalProbe2026/CausalProbe2026-H.rewritten.json
"""
import json
import re
import statistics as st
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

STOP = set("a an the of to in on for and or but is are was were be been it its this that with as at by "
           "from into than so not no if their they them he she his her we our you your who which what "
           "why how when where while also more can could would should will may might has have had do "
           "does did about over after before between during through up down out per via because".split())


def content_words(t):
    return {w.lower().rstrip("s") for w in re.findall(r"[A-Za-z][A-Za-z'’\-]+|\d[\d,\.]*", str(t))
            if w.lower() not in STOP and len(w) > 2}


def stats(items):
    n = len(items)
    longest = overlap = 0
    cov_c, cov_w, gaps = [], [], []
    for x in items:
        ch = [x[f"choice_{i}"] for i in range(1, 5)]
        a = x["answer"] - 1
        ctx = content_words(x["context"])
        lens = [len(str(c)) for c in ch]
        if lens[a] == max(lens) and lens.count(max(lens)) == 1:
            longest += 1
        sc = [len(content_words(c) & ctx) / max(1, len(content_words(c))) for c in ch]
        if sc[a] == max(sc) and sc.count(max(sc)) == 1:
            overlap += 1
        wrong = [s for i, s in enumerate(sc) if i != a]
        cov_c.append(sc[a])
        cov_w += wrong
        gaps.append(sc[a] - sum(wrong) / 3)
    return {
        "items": n,
        "correct is the LONGEST choice": f"{longest / n:.0%}",
        "correct has the HIGHEST paragraph overlap": f"{overlap / n:.0%}",
        "correct answer's words found in paragraph": f"{st.mean(cov_c):.0%}",
        "wrong choices' words found in paragraph": f"{st.mean(cov_w):.0%}",
        "overlap gap (correct - wrong)": f"{st.mean(gaps):+.2f}",
    }


def main():
    specs = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]
    if not specs:
        raise SystemExit(__doc__)
    res = {}
    for name, path in specs:
        with open(path, encoding="utf-8") as f:
            res[name] = stats(json.load(f))
    rows = list(next(iter(res.values())).keys())
    print(f"{'':46s}" + "".join(f"{n:>16s}" for n in res))
    for r in rows:
        print(f"{r:46s}" + "".join(f"{str(res[n][r]):>16s}" for n in res))
    print("\n(random guessing = 25% for the two shortcut rows)")


if __name__ == "__main__":
    main()
