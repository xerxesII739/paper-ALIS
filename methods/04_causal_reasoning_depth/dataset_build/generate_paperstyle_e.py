"""
Paper-style E set: the CausalProbe-E process (paper Section 6.1, Figure 8/14a/14d): summarise the
article, then generate a similar Q&A from the summary, shown one worked example.

Compared with our earlier generate_qa_causalprobe_e.py, this prompt keeps ONLY the paper's sentence plus
format lines. It deliberately drops our extra instructions ("answerable DIRECTLY from the summary, not
outside knowledge", "a why or what-is-the-result question", "at least one reversed distractor"), and
says nothing about whether the paragraph states the answer.

Usage:
    python generate_paperstyle_e.py --in data/raw_articles/paperstyle_E_pool.jsonl \
        --out ../benchmarks/CausalProbe2026-PaperStyle-E2/v3full/E.raw.json --per-topic-target 20
"""
import argparse

from llm_client import call_llm_json
from paperstyle_common import (GENERATOR_PROVIDER, GENERATOR_MODEL, run_generation, summarize)
from generate_qa_causalprobe_e import (EXAMPLE_CONTEXT, EXAMPLE_QUESTION, EXAMPLE_CHOICES, EXAMPLE_ANSWER)

SYSTEM = ("You are building a causal-reasoning multiple-choice benchmark for evaluating large language "
          "models, following the CausalProbe-2024 methodology.")

PROMPT = """Here is an example of a benchmark item (CausalProbe-E style):

Example context: "{example_context}"
Example question: "{example_question}"
Example choice_1: "{c1}"
Example choice_2: "{c2}"
Example choice_3: "{c3}"
Example choice_4: "{c4}"
Example answer: {example_answer}

Using the following article summary, create a similar multiple-choice question and answer.

Article summary:
{summary}

Format: "context" is a short paragraph; exactly 4 choices, ONE correct; "answer" is the 1-based index (1-4) of
the correct choice. Write the three wrong choices at least as long and as detailed as the correct choice, so
that the correct choice is NOT the longest of the four, and make them plausible, drawing on details from the
article.{extra}

Respond with ONLY a JSON object, no other text, in this exact shape:
{{"context": "...", "question": "...", "choice_1": "...", "choice_2": "...", "choice_3": "...", "choice_4": "...", "answer": <1-4>}}
"""

# Optional (--overlap-instruction): stops the correct choice being the one that copies the paragraph's words.
# Off by default so the original E set can be reproduced exactly.
OVERLAP_EXTRA = (" Write each wrong choice so that it reuses the paragraph's wording about as much as the correct "
                 "choice does (the wrong choices should echo the paragraph's names and phrases, and the correct "
                 "choice should not simply restate the paragraph).")

# Stronger version (--overlap-instruction 2): the correct choice is paraphrased, the wrong ones copy the wording.
OVERLAP_EXTRA_2 = (" Express the correct choice in your own words, avoiding the paragraph's exact names and phrases "
                   "where you can. Each wrong choice should instead reuse the paragraph's exact names and phrases, "
                   "so that matching words with the paragraph does not point to the correct choice.")

# Middle version (--overlap-instruction 3): version 1 was too weak (62% overlap shortcut), version 2 overshot (12%).
OVERLAP_EXTRA_3 = (" Keep the correct choice's key names and terms from the paragraph but put the rest in your own "
                   "words, so it does not copy the paragraph. Each wrong choice should reuse the paragraph's exact "
                   "names and phrases, so that matching words with the paragraph does not clearly point to the "
                   "correct choice.")

_extra = ""


def make_item(art):
    summary = summarize(art)
    qa = call_llm_json(PROMPT.format(example_context=EXAMPLE_CONTEXT, example_question=EXAMPLE_QUESTION,
                                     c1=EXAMPLE_CHOICES[0], c2=EXAMPLE_CHOICES[1], c3=EXAMPLE_CHOICES[2],
                                     c4=EXAMPLE_CHOICES[3], example_answer=EXAMPLE_ANSWER, summary=summary,
                                     extra=_extra),
                       system=SYSTEM, max_tokens=1500, temperature=0.7,
                       provider=GENERATOR_PROVIDER, model=GENERATOR_MODEL)
    qa["summary"] = summary
    return qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-topic-target", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overlap-instruction", nargs="?", const=1, type=int, default=0, choices=[0, 1, 2, 3],
                    help="1 = wrong choices reuse the paragraph's wording; 2 = stronger (correct choice "
                         "paraphrased, wrong choices copy the wording); 0 = off (default)")
    args = ap.parse_args()
    global _extra
    _extra = {0: "", 1: OVERLAP_EXTRA, 2: OVERLAP_EXTRA_2, 3: OVERLAP_EXTRA_3}[args.overlap_instruction]
    run_generation(args.pool, args.out, args.per_topic_target, args.seed, make_item, "paperstyle-E")


if __name__ == "__main__":
    main()
