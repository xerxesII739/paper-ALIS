"""
Builds a NEW version of CausalProbe2026-H in which only the three WRONG choices
of every item are rewritten. The context, the question and the correct answer are
copied unchanged, and the input file is never modified.

Why: the shortcut check showed that in H the correct choice repeats the paragraph's
wording far more than the wrong choices do (it has the highest paragraph overlap in
66% of items, vs 25% by chance), so models can win by matching words. The new wrong
choices reuse real details from the paragraph in a relationship the paragraph does
not support (a true fact that answers a different question, cause and effect swapped,
or another event's cause/effect attached to this one), at a length similar to the
correct answer, so word matching no longer points at the right answer.

This is an edit after the paper's four-step H method (disclose it in the report).
The rewritten file has no verify_* fields: run verify_qa.py on it afterwards.

Usage:
    python rewrite_distractors_h.py \
        --in ../benchmarks/CausalProbe2026/CausalProbe2026-H.json \
        --out ../benchmarks/CausalProbe2026/CausalProbe2026-H.rewritten.json
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from llm_client import call_llm_json, LLMError
from qa_common import balanced_position_pool, assign_answer_position
from generate_qa_causalprobe_e import GENERATOR_PROVIDER, GENERATOR_MODEL

SYSTEM = ("You are editing a causal-reasoning multiple-choice benchmark so that it is harder "
          "for strong language models. You only rewrite the wrong choices.")

PROMPT = """Context: {context}
Question: {question}
Correct answer: {correct}

Current wrong choices (too easy, do NOT reuse them):
1. {w1}
2. {w2}
3. {w3}

Rewrite the THREE wrong choices so the question is harder. Do not change the context, the question or the correct answer.

Rules:
- Each wrong choice must reuse real details and wording from the Context, but state a relationship that the Context does NOT support as the answer to this question. Good ways to do this: (a) a true fact from the Context that answers a different question, (b) the cause and effect swapped, (c) the cause or effect of a different event in the Context attached to this one.
- Do not invent names, numbers or events: everything must come from the Context.
- Vary the types (a), (b), (c) where the Context allows.
- Each wrong choice is a complete statement with a similar length to the correct answer (within roughly 30% of its word count) and the same style, so the correct answer cannot be spotted from its wording.
- No wrong choice may be correct or arguably correct, and none may repeat the correct answer.
{retry_note}
Respond with ONLY a JSON object, no other text, in this exact shape:
{{"wrong_choices": ["...", "...", "..."]}}
"""


def words(t):
    return len(t.split())


def check(wrong, correct):
    """Return an error string, or None if the three wrong choices are acceptable."""
    if not isinstance(wrong, list) or len(wrong) != 3:
        return "give exactly three wrong choices"
    wrong = [str(w).strip() for w in wrong]
    if any(not w for w in wrong):
        return "no wrong choice may be empty"
    low = [w.lower().rstrip(".") for w in wrong]
    if len(set(low)) < 3:
        return "the three wrong choices must be different from each other"
    if correct.lower().rstrip(".") in low:
        return "a wrong choice repeats the correct answer"
    cw = max(1, words(correct))
    for w in wrong:
        r = words(w) / cw
        if r < 0.6 or r > 1.5:
            return (f"the wrong choice '{w[:60]}...' has {words(w)} words but the correct answer "
                    f"has {words(correct)}; keep each within about 30% of the correct answer's length")
    return None


def rewrite_one(item, attempts=3):
    a = item["answer"]
    correct = item[f"choice_{a}"]
    old = [item[f"choice_{i}"] for i in range(1, 5) if i != a]
    note = ""
    if item.get("verify_check1_reason"):  # repair pass: tell the model what the verifier objected to
        note = ("\nA verifier rejected the previous wrong choices: " + item["verify_check1_reason"]
                + " Make sure NO new wrong choice is supported by the Context as an answer to this "
                  "question; change what each one says, not only its wording.\n")
    last_err = None
    for _ in range(attempts):
        prompt = PROMPT.format(context=item["context"], question=item["question"], correct=correct,
                               w1=old[0], w2=old[1], w3=old[2], retry_note=note)
        try:
            out = call_llm_json(prompt, system=SYSTEM, max_tokens=1500, temperature=0.7,
                                provider=GENERATOR_PROVIDER, model=GENERATOR_MODEL)
        except LLMError as e:
            last_err = str(e)
            continue
        wrong = out.get("wrong_choices") if isinstance(out, dict) else None
        err = check(wrong, correct)
        if err is None:
            return [str(w).strip() for w in wrong], None
        last_err = err
        note = f"\nYour previous attempt was rejected: {err}. Fix this.\n"
    return None, last_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        items = json.load(f)
    print(f"Rewriting the wrong choices of {len(items)} items with {GENERATOR_MODEL} "
          f"({args.workers} workers)...", flush=True)

    t0 = time.monotonic()
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(rewrite_one, it): it["id"] for it in items}
        done = 0
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()
            done += 1
            if done % 10 == 0 or done == len(items):
                print(f"  {done}/{len(items)} done", flush=True)

    rng = random.Random(args.seed)
    by_topic = {}
    for it in items:
        by_topic.setdefault(it["topic"], []).append(it)
    new_items, failed = [], []
    for topic, topic_items in sorted(by_topic.items()):
        pool_pos = balanced_position_pool(len(topic_items), rng)
        for i, it in enumerate(topic_items):
            a = it["answer"]
            correct = it[f"choice_{a}"]
            old_choices = [it[f"choice_{k}"] for k in range(1, 5)]
            wrong, err = results[it["id"]]
            if wrong is None:  # keep the original wrong choices if the rewrite kept failing
                wrong = [it[f"choice_{k}"] for k in range(1, 5) if k != a]
                failed.append((it["id"], err))
            first_pass = "original_choices" in it  # repair pass: keep the ORIGINAL choices, not pass 1
            new = {k: v for k, v in it.items() if not k.startswith("verify_")}
            new["choice_1"], new["choice_2"], new["choice_3"], new["choice_4"] = [correct] + wrong
            new["answer"] = 1
            assign_answer_position(new, pool_pos[i], rng)
            new["original_choices"] = it["original_choices"] if first_pass else old_choices
            new["original_answer"] = it["original_answer"] if first_pass else a
            new["rewritten"] = it["id"] not in {f[0] for f in failed}
            new_items.append(new)
    new_items.sort(key=lambda x: x["id"])

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(new_items, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(new_items)} items to {args.out} in {time.monotonic() - t0:.0f}s "
          f"({len(failed)} kept their original wrong choices)", flush=True)
    for iid, err in failed:
        print(f"  [kept original] id={iid}: {err}", flush=True)


if __name__ == "__main__":
    main()
