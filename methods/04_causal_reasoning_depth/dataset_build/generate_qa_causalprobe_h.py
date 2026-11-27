"""
Generates CausalProbe2026-H, following the CausalProbe-H construction in the
paper (Section 6.1, Figure 14a-d). Unlike E (summarize -> generate), H uses a
four-step process per article, built around MADE-UP FALSE cause-effect pairs:

  1. Summarize the article                        (Figure 14a)
  2. Extract the correct cause-effect pairs       (Figure 14b)
  3. Make up false cause-effect pairs             (Figure 14c)
  4. Generate a multiple-choice question from the correct AND false pairs,
     where the answer is the correct pair         (Figure 14d)

The false pairs are what make H harder than E: they act as counterfactual
distractors ("a disturbance term"), testing whether a model picks the real
cause-effect relation over a plausible-sounding made-up one.

Same output schema as E (context, question, choice_1..4, answer), so
verify_qa.py, apply_drops.py, rebalance_topics.py and eval_closed_weight.py
all work unchanged on the result. Extra provenance fields: topic, source_url,
source, pub_date, summary, correct_pairs, false_pairs.

Articles: the same cleaned pool as E (data/raw_articles/*_clean.jsonl), but
--exclude skips every article E already used, so H and E never share an
article (the team's decision: independent sets).

Same generator as E (claude-sonnet-5) and the same worked-example approach,
using the first item of the paper's own CausalProbe-H.json as the reference.
Deviation from the paper (disclose in the report): the paper ran steps 1-4 as
one chat with GPT-3.5 turbo; here each step is a separate call that is shown
the previous steps' outputs, and steps 2-4 ask for JSON so the result can be
parsed.

Usage:
    python generate_qa_causalprobe_h.py \
        --in data/raw_articles/guardian_v3_clean.jsonl data/raw_articles/bbc_v3_clean.jsonl \
        --exclude ../benchmarks/CausalProbe2026/CausalProbe2026-E.raw.json \
        --out ../benchmarks/CausalProbe2026/CausalProbe2026-H.raw.json --per-topic-target 20

    (smoke test: add --per-topic-target 1 -> about 8 articles)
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

from llm_client import call_llm_json, LLMError
from qa_common import balanced_position_pool, assign_answer_position, topic_for, validate_item
from generate_qa_causalprobe_e import (
    GENERATOR_PROVIDER, GENERATOR_MODEL, summarize_article, load_jsonl,
)

GENERATOR_SYSTEM = (
    "You are building a causal-reasoning multiple-choice benchmark for evaluating "
    "large language models, following the CausalProbe-2024 methodology (the Hard "
    "version, which uses made-up false cause-effect pairs as distractors)."
)

# Reference item: CausalProbe-H.json id=1 from the original paper's repo
# (the paper adopts the highest-quality generated item as the worked example).
EXAMPLE_CONTEXT = ("Journalists are facing criticism for contributing to the hype surrounding "
                   "artificial intelligence (AI) and not accurately reporting on its capabilities "
                   "and limitations. The surge in interest in AI has led to increased media "
                   "coverage, with some experts calling for more balanced reporting that "
                   "highlights both the positive and negative aspects of AI.")
EXAMPLE_QUESTION = ("What is the result of the surge in interest in artificial intelligence (AI) "
                    "in terms of media coverage?")
EXAMPLE_CHOICES = [
    "Increased scrutiny on AI by journalists.",
    "More balanced reporting on the positive and negative aspects of AI.",
    "Greater responsibility on the media to report on AI accurately.",
    "Improved understanding of AI technologies by journalists.",
]
EXAMPLE_ANSWER = 3

PAIRS_PROMPT_TMPL = """Article summary:
{summary}

List the cause and effect pairs in this summary.

Only include pairs the summary explicitly states (a stated cause and its stated effect). Do not infer new ones.
Respond with ONLY a JSON object, no other text, in this exact shape (2-4 pairs):
{{"pairs": [{{"cause": "...", "effect": "..."}}]}}
"""

FALSE_PROMPT_TMPL = """Article summary:
{summary}

Correct cause and effect pairs from this summary:
{pairs_text}

Can you also make the false cause and effect pairs using this summary?

Respond with ONLY a JSON object, no other text, in this exact shape (2-4 false pairs):
{{"false_pairs": [{{"cause": "...", "effect": "..."}}]}}
"""

GENERATE_PROMPT_TMPL = """Here is an example of a high-quality benchmark item in the CausalProbe-H style:

Example context: "{example_context}"
Example question: "{example_question}"
Example choice_1: "{example_choice_1}"
Example choice_2: "{example_choice_2}"
Example choice_3: "{example_choice_3}"
Example choice_4: "{example_choice_4}"
Example answer: {example_answer}

Article summary:
{summary}

Correct cause-effect pairs:
{pairs_text}

False cause-effect pairs:
{false_text}

Can you make a multiple-choice test, using the cause-effect pairs and false cause-effect pairs?
The answer to this multiple-choice test should be the correct cause-effect pair.

Requirements:
- "context": a short paragraph (2-5 sentences), written in your own words, matching the style of the example. The paragraph must state the cause-and-effect fact that answers the question, so the question can be answered from the paragraph alone.
- "question": a "why" or "what is the result of" question about ONE of the correct pairs (asking for its cause or its effect), answerable directly from the summary.
- Exactly 4 choices. ONE correct: the cause (or effect) from the correct pair. The other 3 must be built from the false pairs (or the false cause/effect side of them): plausible, but NOT supported by the summary as the answer to this question.
- Make the wrong choices tempting: each should reuse real details from the summary but with the wrong relationship (for example a reversed cause and effect, or the effect of a different pair), not an obviously invented or unrelated fact. All four choices should be similar in length and style, so the correct one cannot be spotted from its wording.
- "answer": the 1-based index (1-4) of the correct choice.

Respond with ONLY a JSON object, no other text, in this exact shape:
{{"context": "...", "question": "...", "choice_1": "...", "choice_2": "...", "choice_3": "...", "choice_4": "...", "answer": <1-4>}}
"""


def pairs_to_text(pairs):
    return "\n".join(f"{i}. Cause: {p['cause']}\n   Effect: {p['effect']}" for i, p in enumerate(pairs, 1))


def clean_pairs(raw, key):
    pairs = raw.get(key) if isinstance(raw, dict) else None
    out = []
    for p in pairs or []:
        if isinstance(p, dict) and str(p.get("cause", "")).strip() and str(p.get("effect", "")).strip():
            out.append({"cause": str(p["cause"]).strip(), "effect": str(p["effect"]).strip()})
    return out


def extract_pairs(summary):
    raw = call_llm_json(PAIRS_PROMPT_TMPL.format(summary=summary), system=GENERATOR_SYSTEM,
                         max_tokens=2000, temperature=0.3,
                         provider=GENERATOR_PROVIDER, model=GENERATOR_MODEL)
    return clean_pairs(raw, "pairs")


def make_false_pairs(summary, pairs):
    raw = call_llm_json(FALSE_PROMPT_TMPL.format(summary=summary, pairs_text=pairs_to_text(pairs)),
                         system=GENERATOR_SYSTEM, max_tokens=2000, temperature=0.7,
                         provider=GENERATOR_PROVIDER, model=GENERATOR_MODEL)
    return clean_pairs(raw, "false_pairs")


def generate_question(summary, pairs, false_pairs):
    prompt = GENERATE_PROMPT_TMPL.format(
        example_context=EXAMPLE_CONTEXT, example_question=EXAMPLE_QUESTION,
        example_choice_1=EXAMPLE_CHOICES[0], example_choice_2=EXAMPLE_CHOICES[1],
        example_choice_3=EXAMPLE_CHOICES[2], example_choice_4=EXAMPLE_CHOICES[3],
        example_answer=EXAMPLE_ANSWER, summary=summary,
        pairs_text=pairs_to_text(pairs), false_text=pairs_to_text(false_pairs),
    )
    return call_llm_json(prompt, system=GENERATOR_SYSTEM, max_tokens=2500, temperature=0.7,
                          provider=GENERATOR_PROVIDER, model=GENERATOR_MODEL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--exclude", nargs="*", default=[],
                     help="JSON/JSONL files whose items have source_url or url; those articles are skipped "
                          "(pass the E raw file so H uses articles E never used)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-topic-target", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    excluded = set()
    for path in args.exclude:
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
        rows = json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
        excluded |= {r.get("source_url") or r.get("url") for r in rows} - {None}

    articles = [a for a in load_jsonl(args.inputs) if a.get("url") not in excluded]
    by_topic = {}
    for art in articles:
        by_topic.setdefault(topic_for(art), []).append(art)

    article_rng = random.Random(args.seed)
    for topic_articles in by_topic.values():
        article_rng.shuffle(topic_articles)

    print(f"[CausalProbe-H, 4-step process] {len(articles)} usable articles after excluding "
          f"{len(excluded)} already used, across {len(by_topic)} topics, aiming for "
          f"{args.per_topic_target}/topic:", flush=True)
    for topic, topic_articles in sorted(by_topic.items()):
        flag = "  <-- fewer than target" if len(topic_articles) < args.per_topic_target else ""
        print(f"  {topic}: {len(topic_articles)} available{flag}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    backup_path = args.out + ".partial.jsonl"
    backup_f = open(backup_path, "a", encoding="utf-8")

    qa_items = []
    next_id = 1
    shuffle_rng = random.Random(args.seed + 1)
    topic_counts = {}
    run_start = time.monotonic()
    try:
        for topic, topic_articles in sorted(by_topic.items()):
            position_pool = balanced_position_pool(args.per_topic_target, shuffle_rng)
            topic_items = []
            for i, art in enumerate(topic_articles, 1):
                if len(topic_items) >= args.per_topic_target:
                    break
                t0 = time.monotonic()
                try:
                    summary = summarize_article(art)                       # step 1
                    pairs = extract_pairs(summary)                         # step 2
                    if not pairs:
                        print(f"  [{topic} {i}/{len(topic_articles)}] no explicit cause-effect pair, skipping - "
                              f"{art.get('title', '')[:55]}", flush=True)
                        continue
                    false_pairs = make_false_pairs(summary, pairs)         # step 3
                    if not false_pairs:
                        print(f"  [{topic} {i}/{len(topic_articles)}] no false pairs produced, skipping - "
                              f"{art.get('title', '')[:55]}", flush=True)
                        continue
                    qa = generate_question(summary, pairs, false_pairs)    # step 4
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
                qa["correct_pairs"] = pairs
                qa["false_pairs"] = false_pairs
                next_id += 1
                topic_items.append(qa)
                qa_items.append(qa)
                backup_f.write(json.dumps(qa, ensure_ascii=False) + "\n")
                backup_f.flush()
                print(f"  [{topic} {i}/{len(topic_articles)}] ({elapsed:4.1f}s) generated item "
                      f"{len(topic_items)}/{args.per_topic_target} - {art.get('title', '')[:55]}", flush=True)

            topic_counts[topic] = len(topic_items)
            if len(topic_items) < args.per_topic_target:
                print(f"  [warn] {topic}: only reached {len(topic_items)}/{args.per_topic_target} "
                      f"(ran out of usable articles for this topic)", flush=True)
    finally:
        backup_f.close()

    total_elapsed = time.monotonic() - run_start
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(qa_items, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(qa_items)} Q&A items to {args.out} in {total_elapsed:.0f}s", flush=True)
    print("Per-topic counts: " + ", ".join(f"{t}={c}" for t, c in sorted(topic_counts.items())), flush=True)


if __name__ == "__main__":
    main()
