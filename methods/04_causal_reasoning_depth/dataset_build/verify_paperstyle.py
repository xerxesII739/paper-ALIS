"""
Stage 3 of the paper-style pipeline: automatic checks for items whose answer need NOT be stated in the
paragraph (so verify_qa.py's "answer is supported by the context" check does not apply).

Per item, three calls (all checkers are OUTSIDE the evaluation roster):
  - blind pick by GPT-4.1                        -> verify_pick_gpt41
  - blind pick by Gemini 3.6 Flash               -> verify_pick_gemini
  - plausibility check by GPT-4.1 (marked key shown): is the key the most plausible causal answer,
    are the other choices clearly less plausible, is it genuine cause and effect?

Written into the fields the review-sheet script already reads:
  verify_check1 = "passed" | "flagged"           (plausibility check; reason in verify_check1_reason)
  verify_check2 = "confirmed"      both blind picks match the key
                  "one_disagrees"  exactly one blind pick differs from the key (KEPT: likely just a hard item)
                  "both_disagree"  both differ from the key (finalise_paperstyle.py drops these)
                  "inconclusive"   a check failed to run

Rule (agreed): an item is dropped only when BOTH checkers disagree with the key. Keeping only items both
checkers get right would bias the set toward easy items.

Usage:
    python verify_paperstyle.py --in ../benchmarks/CausalProbe2026-PaperStyle-E2/v3full/E.raw.json \
        --out ../benchmarks/CausalProbe2026-PaperStyle-E2/v3full/E.verified.json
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

PICK_PROVIDERS = {"gpt41": ("openai", "gpt-4.1"), "gemini": ("google", "gemini-3.6-flash")}

PICK_SYSTEM = "You are answering a multiple-choice causal-reasoning question, independently and carefully."
PICK_PROMPT = """Context: {context}
Question: {question}
Choices:
1. {choice_1}
2. {choice_2}
3. {choice_3}
4. {choice_4}

Which choice is correct? Respond with ONLY a JSON object, no other text:
{{"answer": <1-4>}}
"""

PLAUS_SYSTEM = ("You are a strict reviewer of a causal-reasoning multiple-choice benchmark. Be skeptical by "
                "default; the correct answer does not have to be stated in the Context, it can follow from "
                "the Context plus general knowledge.")
PLAUS_PROMPT = """Context: {context}
Question: {question}
Choices:
1. {choice_1}
2. {choice_2}
3. {choice_3}
4. {choice_4}
Marked correct answer: {answer} ({marked_text})

Evaluate the item:
(a) KEY: given the Context and general knowledge, is the marked answer the most plausible correct answer?
(b) WRONG: are all the other choices clearly less plausible, none of them equally correct?
(c) CAUSAL: does the question ask about genuine cause and effect (not mere correlation or sequence)?

Respond with ONLY a JSON object, no other text:
{{"key": <true/false>, "wrong": <true/false>, "causal": <true/false>, "reason": "<one short sentence for any false, else empty>"}}
"""


def pick(which, item):
    prov, model = PICK_PROVIDERS[which]
    try:
        out = call_llm_json(PICK_PROMPT.format(**{k: item[k] for k in
                            ("context", "question", "choice_1", "choice_2", "choice_3", "choice_4")}),
                            system=PICK_SYSTEM, max_tokens=300, provider=prov, model=model)
        a = out.get("answer") if isinstance(out, dict) else None
        return a if a in (1, 2, 3, 4) else None
    except LLMError:
        return None


def plausibility(item):
    try:
        out = call_llm_json(PLAUS_PROMPT.format(
            context=item["context"], question=item["question"], choice_1=item["choice_1"],
            choice_2=item["choice_2"], choice_3=item["choice_3"], choice_4=item["choice_4"],
            answer=item["answer"], marked_text=item[f"choice_{item['answer']}"]),
            system=PLAUS_SYSTEM, max_tokens=300, provider="openai", model="gpt-4.1")
        ok = bool(out.get("key")) and bool(out.get("wrong")) and bool(out.get("causal"))
        return ok, out.get("reason", "")
    except LLMError as e:
        return None, str(e)[:200]


def check(item):
    item = dict(item)
    p1, p2 = pick("gpt41", item), pick("gemini", item)
    ok, reason = plausibility(item)
    item["verify_pick_gpt41"], item["verify_pick_gemini"] = p1, p2
    item["verify_check1"] = "passed" if ok else "flagged" if ok is False else "error"
    item["verify_check1_reason"] = reason
    if p1 is None or p2 is None:
        item["verify_check2"] = "inconclusive"
    else:
        wrong = (p1 != item["answer"]) + (p2 != item["answer"])
        item["verify_check2"] = ["confirmed", "one_disagrees", "both_disagree"][wrong]
    return item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    with open(args.input, encoding="utf-8") as f:
        items = json.load(f)
    print(f"Checking {len(items)} items with GPT-4.1 and Gemini 3.6 Flash...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        out = list(ex.map(check, items))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("plausibility check:", dict(collections.Counter(x["verify_check1"] for x in out)), flush=True)
    print("blind picks vs key:", dict(collections.Counter(x["verify_check2"] for x in out)), flush=True)
    both = sum(1 for x in out if x["verify_check2"] == "both_disagree")
    print(f"{both} items have both checkers disagreeing with the key (dropped by finalise_paperstyle.py); "
          f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
