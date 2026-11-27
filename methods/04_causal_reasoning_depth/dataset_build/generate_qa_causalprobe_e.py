"""
PRIMARY dataset generation script, replacing the earlier filter+generate
pipeline. Matches CausalProbe-E's actual construction process from the paper
(Section 6.1): "we first query GPT-3.5 turbo to analyze an example data...
then we offer GPT-3.5 turbo articles and ask it to generate Q&A pairs
similar to the example data" (Figure 14a: summarize, Figure 14d: generate).

Two-step process per article, NO separate causal-content filter beforehand
(the original CausalProbe-E process never had one -- that was our own
addition, and keeping it would be a deviation from E's actual method, which
matters because this dataset exists specifically to be COMPARED against the
paper's reported results):

  1. Summarize the raw article (call 1).
  2. Generate the Q&A from that summary, shown a real worked CausalProbe-E
     example as a style/format reference (call 2) -- matching the paper's
     actual Figure 14d prompt shape exactly: no pre-check, no self-reported
     causality decision, the model just writes a question every time. Weak
     or fabricated causal claims are NOT filtered here -- they're caught
     downstream by verify_qa.py's Check 1 (faithfulness/soundness/relevance),
     which flags rather than discards, same role the paper's own manual
     item-by-item review played after generation.

Usage:
    python generate_qa_causalprobe_e.py --in data/raw_articles/guardian_v3.jsonl data/raw_articles/bbc_v3.jsonl \
        --out ../benchmarks/CausalProbe2026/CausalProbe2026-E.json --per-topic-target 20
"""
import argparse
import json
import os
import random
import sys
import time

try:  # Windows terminals default to cp1252, which can't print many article titles
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from llm_client import call_llm, call_llm_json, LLMError
from qa_common import (
    truncate_body, balanced_position_pool, assign_answer_position,
    topic_for, validate_item,
)

GENERATOR_PROVIDER = "anthropic"
GENERATOR_MODEL = "claude-sonnet-5"

SUMMARIZE_SYSTEM = "You are a careful summarizer producing concise, faithful article summaries."
SUMMARIZE_PROMPT_TMPL = """Article title: {title}

Article body:
{body}

Summarize this article in 3-6 sentences. Preserve any stated cause-and-effect
relationships clearly and precisely -- do not soften, generalize, or drop them.

Respond with ONLY the summary text, no other commentary, no preamble."""

# Real CausalProbe-E item (id=1 from benchmarks/CausalProbe2024/CausalProbe-E.json),
# used as the worked example/style reference, matching the paper's own approach
# of anchoring generation to one curated reference example.
EXAMPLE_CONTEXT = ("Journalists are facing challenges in accurately reporting on artificial "
                    "intelligence (AI) due to the hype and misconceptions surrounding the "
                    "technology. While AI has gained significant attention in recent years, "
                    "media coverage often exaggerates the capabilities of AI, leading to "
                    "misunderstandings and sensationalism. Experts in the field emphasize the "
                    "need for journalists to educate the public about AI and provide more "
                    "balanced reporting on its uses and risks.")
EXAMPLE_QUESTION = "Why are journalists struggling to accurately report on artificial intelligence, according to the article?"
EXAMPLE_CHOICES = [
    "Journalists lack the necessary expertise to understand AI technology.",
    "The media tends to focus only on the negative aspects of AI.",
    "There is too much hype and misinformation surrounding AI in the media.",
    "Journalists are not interested in covering AI topics.",
]
EXAMPLE_ANSWER = 3

GENERATOR_SYSTEM = (
    "You are building a causal-reasoning multiple-choice benchmark for evaluating "
    "large language models, following the CausalProbe-2024 methodology. "
    "You write ONE high-quality question per article summary, matching the style "
    "of the reference example, if the summary supports one."
)

GENERATE_PROMPT_TMPL = """Here is an example of a high-quality causal-reasoning benchmark item,
in the CausalProbe-E style:

Example context: "{example_context}"
Example question: "{example_question}"
Example choice_1: "{example_choice_1}"
Example choice_2: "{example_choice_2}"
Example choice_3: "{example_choice_3}"
Example choice_4: "{example_choice_4}"
Example answer: {example_answer}

Now, using the following article summary, write ONE similar multiple-choice
causal-reasoning question, matching the STYLE and FORMAT of the example above
(similar context length, similar question phrasing, similar choice length).

Article summary:
{summary}

Requirements:
- "context": a short paragraph (2-5 sentences), written in your own words.
- "question": a "why" or "what is the result of" question, answerable DIRECTLY
  from a cause-effect claim in the summary (not outside knowledge, not by
  reversing the claim).
- Exactly 4 choices. ONE correct, directly supported by the claim. The other 3
  plausible but wrong -- at least one MUST be a reversed cause/effect version of
  the same claim (swap which side is the cause and which is the effect).
- "answer": the 1-based index (1-4) of the correct choice.

Respond with ONLY a JSON object, no other text, in this exact shape:
{{"context": "...", "question": "...", "choice_1": "...", "choice_2": "...", "choice_3": "...", "choice_4": "...", "answer": <1-4>}}
"""


def load_jsonl(paths):
    articles = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    articles.append(json.loads(line))
    return articles


def summarize_article(art):
    prompt = SUMMARIZE_PROMPT_TMPL.format(title=art.get("title", ""), body=truncate_body(art.get("body", "")))
    return call_llm(prompt, system=SUMMARIZE_SYSTEM, max_tokens=400, temperature=0.3,
                     provider=GENERATOR_PROVIDER, model=GENERATOR_MODEL)


def generate_from_summary(summary):
    prompt = GENERATE_PROMPT_TMPL.format(
        example_context=EXAMPLE_CONTEXT, example_question=EXAMPLE_QUESTION,
        example_choice_1=EXAMPLE_CHOICES[0], example_choice_2=EXAMPLE_CHOICES[1],
        example_choice_3=EXAMPLE_CHOICES[2], example_choice_4=EXAMPLE_CHOICES[3],
        example_answer=EXAMPLE_ANSWER, summary=summary,
    )
    return call_llm_json(prompt, system=GENERATOR_SYSTEM, max_tokens=700, temperature=0.7,
                          provider=GENERATOR_PROVIDER, model=GENERATOR_MODEL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-topic-target", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    articles = load_jsonl(args.inputs)
    by_topic = {}
    for art in articles:
        by_topic.setdefault(topic_for(art), []).append(art)

    article_rng = random.Random(args.seed)
    for topic_articles in by_topic.values():
        article_rng.shuffle(topic_articles)

    print(f"[CausalProbe-E process, no pre-filter] Loaded {len(articles)} raw articles across "
          f"{len(by_topic)} topics, aiming for {args.per_topic_target}/topic:", flush=True)
    for topic, topic_articles in sorted(by_topic.items()):
        print(f"  {topic}: {len(topic_articles)} available", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    backup_path = args.out + ".partial.jsonl"
    backup_f = open(backup_path, "a", encoding="utf-8")

    qa_items = []
    next_id = 1
    shuffle_rng = random.Random(args.seed + 1)
    topic_counts = {}
    attempted_counts = {}
    run_start = time.monotonic()
    try:
        for topic, topic_articles in sorted(by_topic.items()):
            position_pool = balanced_position_pool(args.per_topic_target, shuffle_rng)
            topic_items = []
            attempted = 0
            for i, art in enumerate(topic_articles, 1):
                if len(topic_items) >= args.per_topic_target:
                    break
                attempted += 1
                t0 = time.monotonic()
                try:
                    summary = summarize_article(art)
                    qa = generate_from_summary(summary)
                except LLMError as e:
                    elapsed = time.monotonic() - t0
                    print(f"  [{topic} {i}/{len(topic_articles)}] ({elapsed:4.1f}s) LLM error, skipping: {e}",
                          file=sys.stderr, flush=True)
                    continue

                elapsed = time.monotonic() - t0
                if not validate_item(qa):
                    print(f"  [{topic} {i}/{len(topic_articles)}] ({elapsed:4.1f}s) invalid item, skipping - "
                          f"{art.get('title', '')[:55]}", flush=True)
                    continue

                qa = assign_answer_position(qa, position_pool[len(topic_items)], shuffle_rng)
                qa["id"] = next_id
                qa["topic"] = topic
                qa["source_url"] = art.get("url")
                qa["source"] = art.get("source")
                qa["pub_date"] = art.get("pub_date")
                qa["summary"] = summary
                next_id += 1
                topic_items.append(qa)
                qa_items.append(qa)
                backup_f.write(json.dumps(qa, ensure_ascii=False) + "\n")
                backup_f.flush()
                print(f"  [{topic} {i}/{len(topic_articles)}] ({elapsed:4.1f}s) generated item "
                      f"{len(topic_items)}/{args.per_topic_target} - {art.get('title', '')[:55]}", flush=True)

            topic_counts[topic] = len(topic_items)
            attempted_counts[topic] = attempted
            if len(topic_items) < args.per_topic_target:
                print(f"  [warn] {topic}: only reached {len(topic_items)}/{args.per_topic_target} "
                      f"(ran out of raw articles for this topic)", flush=True)
    finally:
        backup_f.close()

    total_elapsed = time.monotonic() - run_start
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(qa_items, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(qa_items)} Q&A items to {args.out} in {total_elapsed:.0f}s", flush=True)
    print("Per-topic counts: " + ", ".join(f"{t}={c}" for t, c in sorted(topic_counts.items())), flush=True)
    print("(No causal-claim pre-check anymore -- weak/fabricated claims are caught "
          "downstream by verify_qa.py's Check 1 instead.)", flush=True)


if __name__ == "__main__":
    main()
