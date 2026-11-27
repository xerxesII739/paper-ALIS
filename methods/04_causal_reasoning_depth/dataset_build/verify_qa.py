"""
Verify generated Q&A items (from generate_qa_causalprobe_e.py) with two
independent LLM checks. The verifier model is set in the repo-wide master
config (config/judges.yaml, methods.04_causal_reasoning_depth.qa_verifier),
currently Claude Haiku 4.5. The shipped CausalProbe2026-E was verified with
gpt-4.1, a DIFFERENT provider from the generator (Claude Sonnet 5), so the
verifier would not share the generator's blind spots. Haiku is the same
provider as the generator: on a re-run, treat that independence as lost, or
override qa_verifier in the master config.

Check 1 - Faithfulness + Soundness + Relevance (one call): is the marked
answer directly supported by the context, are the distractors clearly wrong,
is the underlying claim genuine causation (not correlation/reversed/
non-sequitur), and is the question actually anchored to this context (not a
tangent or generic question)?
  -> fails this check: FLAG the item (verify_check1="flagged" + reason) but
     KEEP it in the output -- a human makes the final drop/keep call during
     the manual read-through step, the AI doesn't silently discard anything.
     Check 2 is skipped for flagged items (content's already flagged, no
     need to spend another call on the answer-key check too).

Check 2 - Answer-key integrity (separate call, blind - marked answer is
withheld to avoid anchoring the verifier; only runs if Check 1 passed):
shown only context+question+choices, the verifier independently picks the
correct one. Compared in code against the generator's stored answer.
  -> mismatch: FLAG the item (verify_check2="mismatch" +
     verify_check2_independent_answer) but do NOT auto-correct the answer --
     a human decides which answer is actually right during manual review.

No regenerate-from-source loop, no auto-discard, and no auto-correct: every
item ends up in the output. Three possible states: confirmed (both checks
passed cleanly), flagged (Check 1 failed), or mismatch (Check 1 passed but
Check 2's independent answer disagreed) -- flagged and mismatch items are
what the manual read-through step should look at first.

Usage:
    python verify_qa.py --in ../benchmarks/CausalProbe2026/CausalProbe2026-E.json \
        --out ../benchmarks/CausalProbe2026/CausalProbe2026-E.verified.json
"""
import argparse
import json
import sys
import time

try:  # Windows terminals default to cp1252, which can't print many article titles
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from llm_client import call_llm_json, LLMError

from pathlib import Path

# Judge model comes from the repo-wide master config (config/judges.yaml).
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "config"))
from judge_config import judge_for  # noqa: E402

_VERIFIER = judge_for("04_causal_reasoning_depth", "qa_verifier")
VERIFIER_PROVIDER = _VERIFIER["provider"]
VERIFIER_MODEL = _VERIFIER["model"]

CHECK1_SYSTEM = (
    "You are a strict fact-checker verifying items in a causal-reasoning multiple-choice "
    "benchmark. You are skeptical by default -- only pass items that are unambiguously correct."
)

CHECK1_PROMPT_TMPL = """Context: {context}
Question: {question}
Choices:
1. {choice_1}
2. {choice_2}
3. {choice_3}
4. {choice_4}
Marked correct answer: {answer} ({marked_text})

Evaluate this benchmark item on three criteria:
(a) FAITHFULNESS: Is the marked correct answer DIRECTLY supported by the context (not by
    outside knowledge)? Are the other 3 choices clearly incorrect or unsupported given the
    context (none of them are also arguably correct)?
(b) SOUNDNESS: Does the context describe genuine causation -- not mere correlation, a
    reversed cause/effect direction, or an unrelated non-sequitur?
(c) RELEVANCE: Is the question actually anchored to THIS context -- not a generic question,
    not a tangent, not targeting a minor detail unrelated to the context's main causal claim?

Respond with ONLY a JSON object, no other text:
{{"faithful": <true/false>, "sound": <true/false>, "relevant": <true/false>, "reason": "<one short sentence explaining any failure, or empty string if all pass>"}}
"""

CHECK2_SYSTEM = (
    "You are answering a multiple-choice causal-reasoning question, independently and carefully."
)

CHECK2_PROMPT_TMPL = """Context: {context}
Question: {question}
Choices:
1. {choice_1}
2. {choice_2}
3. {choice_3}
4. {choice_4}

Which choice is correct? Respond with ONLY a JSON object, no other text:
{{"answer": <1-4>}}
"""


def check1_faithfulness_soundness(item):
    marked_text = item[f"choice_{item['answer']}"]
    prompt = CHECK1_PROMPT_TMPL.format(
        context=item["context"], question=item["question"],
        choice_1=item["choice_1"], choice_2=item["choice_2"],
        choice_3=item["choice_3"], choice_4=item["choice_4"],
        answer=item["answer"], marked_text=marked_text,
    )
    result = call_llm_json(prompt, system=CHECK1_SYSTEM, max_tokens=300,
                            provider=VERIFIER_PROVIDER, model=VERIFIER_MODEL)
    passed = bool(result.get("faithful")) and bool(result.get("sound")) and bool(result.get("relevant"))
    return passed, result.get("reason", "")


def check2_answer_key_integrity(item):
    prompt = CHECK2_PROMPT_TMPL.format(
        context=item["context"], question=item["question"],
        choice_1=item["choice_1"], choice_2=item["choice_2"],
        choice_3=item["choice_3"], choice_4=item["choice_4"],
    )
    result = call_llm_json(prompt, system=CHECK2_SYSTEM, max_tokens=100,
                            provider=VERIFIER_PROVIDER, model=VERIFIER_MODEL)
    independent_answer = result.get("answer")
    if independent_answer not in (1, 2, 3, 4):
        return None  # invalid/unusable response, treat as inconclusive
    return independent_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        items = json.load(f)
    print(f"Loaded {len(items)} generated items to verify with {VERIFIER_MODEL} ({VERIFIER_PROVIDER}).",
          flush=True)

    backup_path = args.out + ".partial.jsonl"
    backup_f = open(backup_path, "a", encoding="utf-8")

    kept, flagged, mismatched, inconclusive = 0, 0, 0, 0
    run_start = time.monotonic()
    try:
        for i, item in enumerate(items, 1):
            t0 = time.monotonic()
            try:
                passed1, reason1 = check1_faithfulness_soundness(item)
            except LLMError as e:
                elapsed = time.monotonic() - t0
                print(f"  [{i}/{len(items)}] ({elapsed:4.1f}s) id={item.get('id')} "
                      f"Check1 LLM error, flagging for review: {e}", file=sys.stderr, flush=True)
                item["verify_check1"] = "error"
                item["verify_check1_reason"] = str(e)
                backup_f.write(json.dumps(item, ensure_ascii=False) + "\n")
                backup_f.flush()
                flagged += 1
                continue

            if not passed1:
                elapsed = time.monotonic() - t0
                print(f"  [{i}/{len(items)}] ({elapsed:4.1f}s) id={item.get('id')} "
                      f"FAIL check1 (faithfulness/soundness/relevance): {reason1} -> FLAGGED for review", flush=True)
                item["verify_check1"] = "flagged"
                item["verify_check1_reason"] = reason1
                backup_f.write(json.dumps(item, ensure_ascii=False) + "\n")
                backup_f.flush()
                flagged += 1
                continue

            item["verify_check1"] = "passed"
            try:
                independent_answer = check2_answer_key_integrity(item)
            except LLMError as e:
                elapsed = time.monotonic() - t0
                print(f"  [{i}/{len(items)}] ({elapsed:4.1f}s) id={item.get('id')} "
                      f"Check2 LLM error, keeping as-is: {e}", file=sys.stderr, flush=True)
                item["verify_check2"] = "error"
                backup_f.write(json.dumps(item, ensure_ascii=False) + "\n")
                backup_f.flush()
                kept += 1
                continue

            elapsed = time.monotonic() - t0
            if independent_answer is None:
                print(f"  [{i}/{len(items)}] ({elapsed:4.1f}s) id={item.get('id')} "
                      f"PASS check1, check2 inconclusive -> keep as-is", flush=True)
                item["verify_check2"] = "inconclusive"
                inconclusive += 1
            elif independent_answer != item["answer"]:
                print(f"  [{i}/{len(items)}] ({elapsed:4.1f}s) id={item.get('id')} "
                      f"PASS check1, check2 MISMATCH (generator said {item['answer']}, "
                      f"verifier independently picked {independent_answer}) -> FLAGGED, not auto-fixed", flush=True)
                item["verify_check2"] = "mismatch"
                item["verify_check2_independent_answer"] = independent_answer
                mismatched += 1
            else:
                print(f"  [{i}/{len(items)}] ({elapsed:4.1f}s) id={item.get('id')} PASS both checks", flush=True)
                item["verify_check2"] = "confirmed"

            backup_f.write(json.dumps(item, ensure_ascii=False) + "\n")
            backup_f.flush()
            kept += 1
    finally:
        backup_f.close()

    verified_items = []
    with open(backup_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                verified_items.append(json.loads(line))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(verified_items, f, indent=2, ensure_ascii=False)

    total_elapsed = time.monotonic() - run_start
    print(f"\nVerified {len(items)} items in {total_elapsed:.0f}s -> all {len(verified_items)} kept in output: "
          f"{kept} passed check1 ({mismatched} check2-mismatch flagged, {inconclusive} inconclusive-check2), "
          f"{flagged} FLAGGED for manual review (failed faithfulness/soundness/relevance). "
          f"Saved to {args.out}", flush=True)
    total_flags = flagged + mismatched
    if total_flags:
        print(f"[action needed] {total_flags} items need a manual decision -- "
              f"verify_check1==\"flagged\"/\"error\" ({flagged}) or verify_check2==\"mismatch\" ({mismatched}). "
              f"Review these during your manual read-through and decide whether to keep, drop, or "
              f"(for mismatches) which answer is actually right.",
              flush=True)


if __name__ == "__main__":
    main()
