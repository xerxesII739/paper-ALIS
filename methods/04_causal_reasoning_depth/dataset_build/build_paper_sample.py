"""
Builds a topic-labelled random pool from the ORIGINAL CausalProbe 2024 data (E or H),
so it can be balanced to the same 8 topics / 11 items per topic as our 2026 sets
(then run rebalance_topics.py --target 11 on the pool).

The paper's items carry no topic field, so each sampled item is labelled with one of
our 8 topics by a cheap LLM classifier (gpt-4.1-mini) from its context + question.
This labelling is OUR addition (disclose it in the report); the questions, choices and
answers are the paper's, unchanged (answer positions are reshuffled by the rebalance
step, exactly as for our own sets).

Usage:
    python build_paper_sample.py --in <paper CausalProbe-H.json> --out <pool.json> --pool 700
    python rebalance_topics.py --in <pool.json> --out <sample88.json> --target 11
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

TOPICS = ["World/Conflict", "Economy/Business", "Science", "Environment/Climate",
          "Technology", "Culture", "Health", "Politics"]
CLASSIFIER_PROVIDER, CLASSIFIER_MODEL = "openai", "gpt-4.1-mini"

PROMPT = """Assign this news-based question to exactly ONE topic.

Topics: {topics}

Context: {context}
Question: {question}

Respond with ONLY a JSON object, no other text: {{"topic": "<one of the topics above, spelled exactly>"}}"""


def valid(x):
    return (isinstance(x.get("answer"), int) and x["answer"] in (1, 2, 3, 4)
            and all(x.get(f"choice_{i}") for i in range(1, 5)) and x.get("context") and x.get("question"))


def classify(item):
    try:
        out = call_llm_json(PROMPT.format(topics=", ".join(TOPICS), context=item["context"],
                                          question=item["question"]),
                            max_tokens=60, temperature=0.0,
                            provider=CLASSIFIER_PROVIDER, model=CLASSIFIER_MODEL)
        t = out.get("topic") if isinstance(out, dict) else None
        return t if t in TOPICS else None
    except LLMError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", type=int, default=700)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        data = [x for x in json.load(f) if valid(x)]
    pool = random.Random(args.seed).sample(data, min(args.pool, len(data)))
    print(f"{len(data)} usable items; labelling a random pool of {len(pool)} with {CLASSIFIER_MODEL}...",
          flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        labels = list(ex.map(classify, pool))
    out = []
    for x, t in zip(pool, labels):
        if t:
            y = dict(x)
            y["orig_id"] = x["id"]
            y["topic"] = t
            out.append(y)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    counts = collections.Counter(x["topic"] for x in out)
    print(f"labelled {len(out)} of {len(pool)}; per topic:", dict(sorted(counts.items())), flush=True)
    short = [t for t in TOPICS if counts.get(t, 0) < 11]
    if short:
        print(f"[warn] fewer than 11 items for: {short} -- rerun with a bigger --pool", flush=True)


if __name__ == "__main__":
    main()
