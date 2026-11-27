"""
Shared pieces for the paper-style CausalProbe2026 sets (see ../PIPELINE_PaperStyle.md):
loading the labelled article pools, the paper's own summarise prompt, and a topic-parallel
generation loop used by generate_paperstyle_e.py and generate_paperstyle_h.py.

Unlike our earlier E/H builds, NOTHING here tells the generator whether the paragraph must or
must not state the answer: the prompts are the paper's own sentences plus format lines only.
"""
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from llm_client import call_llm, LLMError
from qa_common import truncate_body, balanced_position_pool, assign_answer_position, validate_item

GENERATOR_PROVIDER = "anthropic"
GENERATOR_MODEL = "claude-sonnet-5"

TOPICS = ["World/Conflict", "Economy/Business", "Science", "Environment/Climate",
          "Technology", "Culture", "Health", "Politics"]

# The paper's Figure 14a prompt ("Please summarize this article.") plus a format line.
SUMMARY_SYSTEM = "You are a careful assistant."
SUMMARY_PROMPT = """Article title: {title}

Article body:
{body}

Please summarize this article.

Respond with ONLY the summary text, no other commentary, no preamble."""


def load_jsonl(paths):
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    return out


def summarize(art):
    prompt = SUMMARY_PROMPT.format(title=art.get("title", ""), body=truncate_body(art.get("body", "")))
    return call_llm(prompt, system=SUMMARY_SYSTEM, max_tokens=500, temperature=0.3,
                    provider=GENERATOR_PROVIDER, model=GENERATOR_MODEL)


def run_generation(pool_path, out_path, target, seed, make_item, label):
    """Generate up to `target` items per topic from a labelled article pool (art["topic"]).

    make_item(art) -> dict with context/question/choice_1..4/answer (+ any extra fields, e.g.
    summary, correct_pairs) or None. Topics run in parallel, one thread each; inside a topic the
    articles are tried in a seeded random order until the target is reached.
    """
    arts = load_jsonl([pool_path])
    by_topic = {}
    for a in arts:
        if a.get("topic") in TOPICS:
            by_topic.setdefault(a["topic"], []).append(a)
    for t, lst in by_topic.items():
        random.Random(seed).shuffle(lst)
    print(f"[{label}] pool: {len(arts)} articles; per topic: "
          + ", ".join(f"{t}={len(by_topic.get(t, []))}" for t in TOPICS), flush=True)

    partial_path = out_path + ".partial.jsonl"
    lock = threading.Lock()
    open(partial_path, "w").close()

    def work(topic):
        rng = random.Random(seed + sum(ord(c) for c in topic))
        positions = balanced_position_pool(target, rng)
        items, attempted = [], 0
        for art in by_topic.get(topic, []):
            if len(items) >= target:
                break
            attempted += 1
            t0 = time.monotonic()
            try:
                qa = make_item(art)
            except LLMError as e:
                print(f"  [{topic}] ({time.monotonic() - t0:4.1f}s) LLM error, skipping: {str(e)[:600]}",
                      flush=True)
                continue
            if not qa or not validate_item(qa):
                print(f"  [{topic}] invalid/empty item, skipping - {art.get('title', '')[:50]}", flush=True)
                continue
            qa = assign_answer_position(qa, positions[len(items)], rng)
            qa["topic"] = topic
            qa["source_url"] = art.get("url")
            qa["source"] = art.get("source")
            qa["pub_date"] = art.get("pub_date")
            items.append(qa)
            with lock:
                with open(partial_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(qa, ensure_ascii=False) + "\n")
                print(f"  [{topic}] {len(items)}/{target} ({time.monotonic() - t0:4.1f}s) "
                      f"{art.get('title', '')[:50]}", flush=True)
        if len(items) < target:
            print(f"  [warn] {topic}: only {len(items)}/{target} (tried {attempted} of "
                  f"{len(by_topic.get(topic, []))} articles)", flush=True)
        return topic, items

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(TOPICS)) as ex:
        results = dict(ex.map(work, TOPICS))
    all_items, next_id = [], 1
    for t in TOPICS:
        for qa in results.get(t, []):
            qa["id"] = next_id
            next_id += 1
            all_items.append(qa)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_items, f, indent=2, ensure_ascii=False)
    print(f"\n[{label}] saved {len(all_items)} items to {out_path} in {time.monotonic() - t0:.0f}s; per topic: "
          + ", ".join(f"{t}={len(results.get(t, []))}" for t in TOPICS), flush=True)
