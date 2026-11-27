"""
How much does each dataset need the paragraph? For every item, GPT-4.1 (outside the generation and review chain)
is shown the paragraph, the question and the MARKED answer, and classifies the answer as:
  stated   - the paragraph says it (nearly) outright
  implied  - the paragraph does not say it, but it follows from the paragraph by simple reasoning
  outside  - it needs knowledge or facts that are NOT in the paragraph
Report only; nothing is filtered or changed.

Usage:
    python check_answer_in_context.py E-new=../benchmarks/.../E.json H-new=../benchmarks/.../H.json ...
    (name=path pairs, same style as dataset_stats.py) [--out ../results_paperstyle/answer_in_context.json]
"""
import argparse
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from llm_client import call_llm_json, LLMError

SYSTEM = "You are a careful reviewer of multiple-choice reading and reasoning questions."
PROMPT = """Paragraph: {context}
Question: {question}
Marked correct answer: {answer_text}

How does the paragraph relate to the marked answer? Choose one:
- "stated": the paragraph says the answer (nearly) outright.
- "implied": the paragraph does not say it outright, but it follows from the paragraph by simple reasoning.
- "outside": it needs knowledge or facts that are NOT in the paragraph.

Respond with ONLY a JSON object, no other text: {{"label": "stated" | "implied" | "outside"}}
"""


JUDGE = {"provider": "openai", "model": "gpt-4.1", "max_tokens": 100}


def classify(item):
    try:
        out = call_llm_json(PROMPT.format(context=item["context"], question=item["question"],
                                          answer_text=item[f"choice_{item['answer']}"]),
                            system=SYSTEM, max_tokens=JUDGE["max_tokens"], provider=JUDGE["provider"],
                            model=JUDGE["model"])
        lab = out.get("label") if isinstance(out, dict) else None
        return lab if lab in ("stated", "implied", "outside") else "error"
    except LLMError:
        return "error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+", help="name=path")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--provider", default="openai", help="judge provider (default openai)")
    ap.add_argument("--model", default="gpt-4.1", help="judge model (default gpt-4.1)")
    ap.add_argument("--max-tokens", type=int, default=100,
                    help="raise this for thinking models (e.g. 2000 for gemini-2.5-pro)")
    args = ap.parse_args()
    JUDGE.update(provider=args.provider, model=args.model, max_tokens=args.max_tokens)
    result = {}
    for spec in args.sets:
        name, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            items = json.load(f)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            labels = list(ex.map(classify, items))
        result[name] = {"n": len(items), "labels": dict(collections.Counter(labels)),
                        "per_item": {str(it.get("id", i)): l for i, (it, l) in enumerate(zip(items, labels))}}
        print(f"{name}: done ({len(items)} items)", flush=True)
    print()
    print(f"{'set':<20}{'n':>5}{'stated':>9}{'implied':>9}{'outside':>9}{'error':>7}")
    for name, r in result.items():
        n = r["n"]
        c = r["labels"]
        print(f"{name:<20}{n:>5}" + "".join(f"{100 * c.get(k, 0) / n:>8.0f}%" for k in ("stated", "implied", "outside"))
              + f"{c.get('error', 0):>7}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
