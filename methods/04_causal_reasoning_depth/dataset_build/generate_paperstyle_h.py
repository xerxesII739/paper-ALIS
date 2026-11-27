"""
Paper-style H set: the CausalProbe-H process (paper Section 6.1, Figure 14a-d), four steps per article:
  1. summarise the article                      ("Please summarize this article.")
  2. list the cause and effect pairs            ("List the cause and effect pairs in this summary.")
  3. make up false cause-effect pairs           ("Can you also make the false cause and effect pairs using this summary?")
  4. multiple-choice question from both         ("Can you make a multiple-choice test, using the cause-effect pairs and
                                                  false cause-effect pairs? The answer to this multiple-choice test
                                                  should be the correct cause-effect pair.")

Compared with our earlier generate_qa_causalprobe_h.py this keeps ONLY the paper's sentences plus format
lines: no "tempting wrong choices" paragraph, no "paragraph must state the answer" line, no "explicitly
stated / 2-4 pairs" extras, no "why / what is the result" rule.

Usage:
    python generate_paperstyle_h.py --in data/raw_articles/paperstyle_H_pool.jsonl \
        --out ../benchmarks/CausalProbe2026-PaperStyle-H2/v2full/H.raw.json --per-topic-target 20
"""
import argparse

from llm_client import call_llm_json
from paperstyle_common import (GENERATOR_PROVIDER, GENERATOR_MODEL, run_generation, summarize)
from generate_qa_causalprobe_h import (EXAMPLE_CONTEXT, EXAMPLE_QUESTION, EXAMPLE_CHOICES, EXAMPLE_ANSWER,
                                       pairs_to_text, clean_pairs)

SYSTEM = ("You are building a causal-reasoning multiple-choice benchmark for evaluating large language "
          "models, following the CausalProbe-2024 methodology (the Hard version, which uses made-up false "
          "cause-effect pairs).")

PAIRS_PROMPT = """Article summary:
{summary}

List the cause and effect pairs in this summary.

Respond with ONLY a JSON object, no other text, in this exact shape:
{{"pairs": [{{"cause": "...", "effect": "..."}}]}}
"""

FALSE_PROMPT = """Article summary:
{summary}

Correct cause and effect pairs from this summary:
{pairs_text}

Can you also make the false cause and effect pairs using this summary?

Respond with ONLY a JSON object, no other text, in this exact shape:
{{"false_pairs": [{{"cause": "...", "effect": "..."}}]}}
"""

QUESTION_PROMPT = """Here is an example of a benchmark item (CausalProbe-H style):

Example context: "{example_context}"
Example question: "{example_question}"
Example choice_1: "{c1}"
Example choice_2: "{c2}"
Example choice_3: "{c3}"
Example choice_4: "{c4}"
Example answer: {example_answer}

Article summary:
{summary}

Correct cause-effect pairs:
{pairs_text}

False cause-effect pairs:
{false_text}

Can you make a multiple-choice test, using the cause-effect pairs and false cause-effect pairs?
The answer to this multiple-choice test should be the correct cause-effect pair.

Format: "context" is a short paragraph; exactly 4 choices, ONE correct; "answer" is the 1-based index (1-4)
of the correct choice.{extra}

Respond with ONLY a JSON object, no other text, in this exact shape:
{{"context": "...", "question": "...", "choice_1": "...", "choice_2": "...", "choice_3": "...", "choice_4": "...", "answer": <1-4>}}
"""

# Optional (--context-instruction): the first paper-style H set came out with the answer stated in the paragraph in
# 76% of items (the paper's data: about 30%). Off by default so that set can be reproduced exactly.
CONTEXT_EXTRA = (" The context should give only background about the situation. It must NOT state or describe the "
                 "correct cause-effect pair; the correct pair should appear only among the choices.")

# Version 1 overshot on a 40-item test (0% stated, 65% needing outside facts, many unanswerable items).
# Version 2: the context keeps the relevant facts but leaves the cause-effect link to the reader.
CONTEXT_EXTRA_2 = (" The context should give the relevant background and facts of the situation, but it should not "
                   "itself state which cause led to which effect. A careful reader should be able to work out the "
                   "correct pair from the context plus general knowledge, and the question must not depend on exact "
                   "figures, names or details that the context does not give.")

_extra = ""


def make_item(art):
    summary = summarize(art)                                                       # step 1
    raw = call_llm_json(PAIRS_PROMPT.format(summary=summary), system=SYSTEM, max_tokens=2000,
                        temperature=0.3, provider=GENERATOR_PROVIDER, model=GENERATOR_MODEL)
    pairs = clean_pairs(raw, "pairs")                                              # step 2
    if not pairs:
        return None
    raw = call_llm_json(FALSE_PROMPT.format(summary=summary, pairs_text=pairs_to_text(pairs)),
                        system=SYSTEM, max_tokens=2000, temperature=0.7,
                        provider=GENERATOR_PROVIDER, model=GENERATOR_MODEL)
    false_pairs = clean_pairs(raw, "false_pairs")                                  # step 3
    if not false_pairs:
        return None
    qa = call_llm_json(QUESTION_PROMPT.format(                                     # step 4
        example_context=EXAMPLE_CONTEXT, example_question=EXAMPLE_QUESTION, c1=EXAMPLE_CHOICES[0],
        c2=EXAMPLE_CHOICES[1], c3=EXAMPLE_CHOICES[2], c4=EXAMPLE_CHOICES[3], example_answer=EXAMPLE_ANSWER,
        summary=summary, pairs_text=pairs_to_text(pairs), false_text=pairs_to_text(false_pairs), extra=_extra),
        system=SYSTEM, max_tokens=2500, temperature=0.7,
        provider=GENERATOR_PROVIDER, model=GENERATOR_MODEL)
    qa["summary"] = summary
    qa["correct_pairs"] = pairs
    qa["false_pairs"] = false_pairs
    return qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-topic-target", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--context-instruction", nargs="?", const=1, type=int, default=0, choices=[0, 1, 2],
                    help="1 = context is background only (overshoots); 2 = context gives the facts but not the "
                         "cause-effect link; 0 = off (default)")
    args = ap.parse_args()
    global _extra
    _extra = {0: "", 1: CONTEXT_EXTRA, 2: CONTEXT_EXTRA_2}[args.context_instruction]
    run_generation(args.pool, args.out, args.per_topic_target, args.seed, make_item, "paperstyle-H")


if __name__ == "__main__":
    main()
