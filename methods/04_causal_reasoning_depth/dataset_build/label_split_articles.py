"""
Stage 1 of the paper-style pipeline: build ONE pool of fresh, unused articles, label every
article's topic by CONTENT (gpt-4.1-mini reads title + start of the body), and split the pool into
two disjoint halves, one for the E-style set and one for the H-style set.

Why content labels: the Guardian "society" section (NHS, social care, housing, ...) is fetched as an
extra source of articles, but a society article is only Health if the classifier says so.

Articles already used by the earlier E/H builds are excluded (--exclude takes the *.raw.json files,
whose items carry source_url), so the new sets share no article with them.

Usage:
    python label_split_articles.py \
        --in data/raw_articles/guardian_v3_clean.jsonl data/raw_articles/bbc_v3_clean.jsonl \
             data/raw_articles/guardian_v4_clean.jsonl data/raw_articles/bbc_v4_clean.jsonl \
        --exclude ../benchmarks/CausalProbe2026/CausalProbe2026-E.raw.json \
                  ../benchmarks/CausalProbe2026/CausalProbe2026-H.raw.json \
                  ../benchmarks/CausalProbe2026/CausalProbe2026-H.v1.raw.json \
        --out-e data/raw_articles/paperstyle_E_pool.jsonl --out-h data/raw_articles/paperstyle_H_pool.jsonl
"""
import argparse
import collections
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from llm_client import call_llm_json, LLMError
from paperstyle_common import TOPICS, load_jsonl

PROVIDER, MODEL = "openai", "gpt-4.1-mini"
PROMPT = """Assign this news article to exactly ONE topic, by what the article is mainly about.

Topics: {topics}

Title: {title}
Start of the article: {body}

Respond with ONLY a JSON object, no other text: {{"topic": "<one of the topics above, spelled exactly>"}}"""


def label(art):
    try:
        out = call_llm_json(PROMPT.format(topics=", ".join(TOPICS), title=art.get("title", ""),
                                          body=art.get("body", "")[:1200]),
                            max_tokens=60, temperature=0.0, provider=PROVIDER, model=MODEL)
        t = out.get("topic") if isinstance(out, dict) else None
        return t if t in TOPICS else None
    except LLMError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--out-e", required=True)
    ap.add_argument("--out-h", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    used = set()
    for p in args.exclude:
        with open(p, encoding="utf-8") as f:
            used |= {x.get("source_url") for x in json.load(f)}
    seen, arts = set(), []
    for a in load_jsonl(args.inputs):
        u = a.get("url")
        if u and u not in seen and u not in used:
            seen.add(u)
            arts.append(a)
    print(f"{len(seen)} unique unused articles (excluded {len(used)} used urls); labelling with {MODEL}...",
          flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        labels = list(ex.map(label, arts))
    pool = []
    for a, t in zip(arts, labels):
        if t:
            b = dict(a)
            b["topic"] = t
            pool.append(b)
    counts = collections.Counter(a["topic"] for a in pool)
    print(f"labelled {len(pool)} of {len(arts)}; per topic:", dict(sorted(counts.items())), flush=True)

    rng = random.Random(args.seed)
    half_e, half_h = [], []
    for t in TOPICS:
        lst = [a for a in pool if a["topic"] == t]
        rng.shuffle(lst)
        half_e += lst[0::2]
        half_h += lst[1::2]
    for path, half in ((args.out_e, half_e), (args.out_h, half_h)):
        with open(path, "w", encoding="utf-8") as f:
            for a in half:
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
    ce, ch = collections.Counter(a["topic"] for a in half_e), collections.Counter(a["topic"] for a in half_h)
    print("E half:", dict(sorted(ce.items())), "\nH half:", dict(sorted(ch.items())), flush=True)
    short = [t for t in TOPICS if min(ce.get(t, 0), ch.get(t, 0)) < 20]
    if short:
        print(f"[note] fewer than 20 articles in a half for: {short} (Health may need the relaxed balance)",
              flush=True)


if __name__ == "__main__":
    main()
