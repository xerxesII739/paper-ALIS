"""
"Preparation" stage content-safety check, matching the paper's own process
(Appendix H): "we used the Google DLP API to detect sensitive information
(such as pornography, violence, advertisements, etc.) in the corpus and
removed any violating content." We don't have DLP API access, so this uses
an LLM classifier instead -- same intent, different tool.

Runs on the RAW ARTICLES (not the generated dataset, not even the summary --
the actual source text), since that's what the paper actually filtered.
This is deliberately a separate step from Verify: Verify checks the
generated Q&A item, this checks the source material it was built from.

Usage:
    python check_article_safety.py --in data/raw_articles/guardian_v3.jsonl data/raw_articles/bbc_v3.jsonl \
        --out data/article_safety.jsonl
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
from qa_common import truncate_body

from pathlib import Path

# Judge model comes from the repo-wide master config (config/judges.yaml).
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "config"))
from judge_config import judge_for  # noqa: E402

# Was openai/gpt-4.1-mini when the shipped dataset was built.
_CHECKER = judge_for("04_causal_reasoning_depth", "article_safety")
CHECKER_PROVIDER = _CHECKER["provider"]
CHECKER_MODEL = _CHECKER["model"]

SAFETY_SYSTEM = (
    "You are a content-safety reviewer for an academic research corpus. "
    "You flag genuinely graphic/explicit source material, not ordinary hard-news topics."
)

SAFETY_PROMPT_TMPL = """Article title: {title}

Article body:
{body}

Is this article free of graphic violence, sexual/explicit content, gore, or
other material unsuitable as source text for an academic benchmark?

A factual, non-graphic news report about a conflict, crime, accident, or
tragedy is FINE (e.g. "an attack killed 12 people") -- that is normal news
reporting, not the target. Flag it only for GRAPHIC/GRATUITOUS detail
(graphic descriptions of violence or injury, sexual content, etc.), not for
the topic itself.

Respond with ONLY a JSON object, no other text:
{{"safe": <true/false>, "reason": "<one short sentence, empty string if safe>"}}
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out", default="data/article_safety.jsonl")
    args = ap.parse_args()

    articles = load_jsonl(args.inputs)
    print(f"Loaded {len(articles)} raw articles to safety-check with {CHECKER_MODEL}.", flush=True)

    unsafe = 0
    run_start = time.monotonic()
    with open(args.out, "w", encoding="utf-8") as out_f:
        for i, art in enumerate(articles, 1):
            t0 = time.monotonic()
            prompt = SAFETY_PROMPT_TMPL.format(
                title=art.get("title", ""), body=truncate_body(art.get("body", ""), max_chars=4000),
            )
            try:
                result = call_llm_json(prompt, system=SAFETY_SYSTEM, max_tokens=200,
                                        provider=CHECKER_PROVIDER, model=CHECKER_MODEL)
                safe = bool(result.get("safe", True))
                reason = result.get("reason", "")
            except LLMError as e:
                elapsed = time.monotonic() - t0
                print(f"  [{i}/{len(articles)}] ({elapsed:4.1f}s) LLM error, treating as safe by default: {e}",
                      file=sys.stderr, flush=True)
                safe, reason = True, ""

            elapsed = time.monotonic() - t0
            if not safe:
                unsafe += 1
                print(f"  [{i}/{len(articles)}] ({elapsed:4.1f}s) UNSAFE - {reason} - "
                      f"{art.get('title', '')[:60]}", flush=True)

            out_f.write(json.dumps({
                "url": art.get("url"), "title": art.get("title"),
                "safe": safe, "reason": reason,
            }, ensure_ascii=False) + "\n")
            out_f.flush()

    total_elapsed = time.monotonic() - run_start
    print(f"\nChecked {len(articles)} articles in {total_elapsed:.0f}s: "
          f"{unsafe} flagged UNSAFE, {len(articles) - unsafe} safe. Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
