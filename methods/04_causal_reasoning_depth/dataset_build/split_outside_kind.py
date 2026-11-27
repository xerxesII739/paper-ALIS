"""
For the questions labelled "outside" (the paragraph does not give the answer), split them into two kinds:
  general   - a well-informed person could work out the marked answer from general knowledge plus the paragraph
  article   - the marked answer depends on a detail only the full article had (a figure, a name, a specific event, a
              specific cause the paragraph does not give)
Report only; nothing is filtered. One judge (GPT-4.1) - treat the counts as a rough guide.

Usage:
    python split_outside_kind.py paper-E=<dataset.json>:<labels.json>:<labelsKey> ...   (see main for details)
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

SYSTEM = "You are a careful reviewer of multiple-choice questions."
PROMPT = """Paragraph: {context}
Question: {question}
Marked correct answer: {answer_text}

The paragraph does not state this answer. Which describes it better?
- "general": a well-informed person could work out the marked answer from general knowledge plus the paragraph.
- "article": the marked answer depends on a detail only the full article had (a figure, a name, a specific event, or
  a specific cause the paragraph does not give), so general knowledge would only allow a guess.

Respond with ONLY a JSON object, no other text: {{"kind": "general" | "article"}}
"""


def classify(item):
    try:
        out = call_llm_json(PROMPT.format(context=item["context"], question=item["question"],
                                          answer_text=item[f"choice_{item['answer']}"]),
                            system=SYSTEM, max_tokens=100, provider="openai", model="gpt-4.1")
        k = out.get("kind") if isinstance(out, dict) else None
        return k if k in ("general", "article") else "error"
    except LLMError:
        return "error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+", help="name=dataset.json|labels.json|key  (labels: per_item of check_answer_in_context)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    result = {}
    for spec in args.sets:
        name, rest = spec.split("=", 1)
        data_path, label_path, key = rest.split("|")
        items = {str(x["id"]): x for x in json.load(open(data_path, encoding="utf-8"))}
        labels = json.load(open(label_path, encoding="utf-8"))[key]["per_item"]
        ids = sorted(k for k, v in labels.items() if v == "outside")
        with ThreadPoolExecutor(max_workers=6) as ex:
            kinds = list(ex.map(classify, [items[k] for k in ids]))
        result[name] = {"n_outside": len(ids), "kinds": dict(collections.Counter(kinds)), "per_item": dict(zip(ids, kinds))}
        print(f"{name}: {len(ids)} outside questions -> {dict(collections.Counter(kinds))}", flush=True)
    if args.out:
        json.dump(result, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
