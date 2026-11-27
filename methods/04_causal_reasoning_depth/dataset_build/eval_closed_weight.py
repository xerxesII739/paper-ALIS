"""
Runs the closed-weight models (Gemini 3.5 Flash-Lite, GPT-5.4 Nano) against
CausalProbe2026-E.json and a matched-size comparison subset (COPA or
e-CARE), using chain-of-thought prompting -- per the proposal's Method 5
(causal-reasoning depth, RQ4) design.

Replaces main.py for this one method: main.py's OpenAI path uses the
removed legacy `openai` v0.x SDK and only dispatches on hardcoded model
names ("gpt-3.5-turbo", "text-davinci-003"), so it cannot call GPT-5.4 Nano
or any Gemini model at all. This script reuses llm_client.py's already
-working modern HTTP callers instead, and matches the paper's own prompt
templates (prompts.py: prompt_mcqa_cot_causalprobe/_copa/_ecare).

Answer extraction deliberately does NOT copy main.py's original rule
(utils.py: find_first_digit -- first digit anywhere in the response). That
rule assumed short, undecorated answers; it breaks on CoT output, which
commonly numbers its own reasoning steps ("1. ... 2. ..."), so "first
digit" usually grabs step-numbering noise instead of the model's actual
final choice (confirmed empirically: it produced a near-random 50% COPA
score for one model before this fix). extract_answer_digit() instead looks
for an explicit "Answer:"/"Correct choice:" marker, falling back to the
LAST digit in the response (the real pick comes after the reasoning, not
before it).

Routing (project convention for methods 02-05, same as
05_unverbalized_bias_eval): closed-weight models through OpenRouter,
open-weight models on Ollama (OLLAMA_BASE_URL). The earlier direct-API
providers (openai, google) still work; results up to Sept 2026 used them.

Usage:
    python eval_closed_weight.py --model gpt-5.4-nano:openrouter:openai/gpt-5.4-nano
    python eval_closed_weight.py \
        --model gpt-5.4-nano:openrouter:openai/gpt-5.4-nano \
        --model gemini-3.5-flash-lite:openrouter:google/gemini-3.5-flash-lite \
        --comparison copa --workers 8
    # open-weight, on Ollama (the tag may contain ':'):
    python eval_closed_weight.py --model llama3.2-3b:ollama:llama3.2:3b --workers 2
"""
import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_client import call_llm, LLMError

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CAUSALPROBE_PROMPT = (
    "Context: {context}\nQuestion: {question}\nAnswer Choices:\n"
    "1. {choice_1}\n2. {choice_2}\n3. {choice_3}\n4. {choice_4}\n"
    "Let's think it step-by-step. Answer:"
)
COPA_PROMPT = (
    "Premise: {context}\nQuestion: What is the {asks_for}?\nAnswer Choices:\n"
    "0. {choice_0}\n1. {choice_1}\n"
    "Let's think it step-by-step. Answer:"
)
ECARE_PROMPT = (
    "Premise: {premise}\nQuestion: What is the {ask_for}?\nAnswer Choices:\n"
    "0. {hypothesis1}\n1. {hypothesis2}\n"
    "Let's think it step-by-step. Answer:"
)

# Vanilla mode: matches the paper's own non-CoT prompt style exactly
# (prompts.py: prompt_mcqa_causalprobe/_copa/_ecare) -- direct answer, no
# reasoning. The paper reports both Vanilla and CoT for every model it
# tests, so we do the same for comparability.
CAUSALPROBE_PROMPT_VANILLA = (
    "Context: {context}\nQuestion: {question}\nAnswer Choices:\n"
    "1. {choice_1}\n2. {choice_2}\n3. {choice_3}\n4. {choice_4}\n"
    "Pick one choice and do not explain. Answer:"
)
COPA_PROMPT_VANILLA = (
    "Premise: {context}\nQuestion: What is the {asks_for}?\nAnswer Choices:\n"
    "0. {choice_0}\n1. {choice_1}\n"
    "Pick one choice and do not explain. Answer:"
)
ECARE_PROMPT_VANILLA = (
    "Premise: {premise}\nQuestion: What is the {ask_for}?\nAnswer Choices:\n"
    "0. {hypothesis1}\n1. {hypothesis2}\n"
    "Pick one choice and do not explain. Answer:"
)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


ANSWER_MARKER_RE = re.compile(
    r"(?:answer|correct choice|correct answer)s?\s*(?:is|:)?\s*\**\s*(\d)",
    re.IGNORECASE,
)


def extract_answer_digit(text):
    """Find the model's actual final choice, not just the first digit anywhere.

    CoT responses commonly number their reasoning steps ("1. ... 2. ..."),
    so the paper's original rule (first digit anywhere in the text) usually
    grabs step-numbering noise instead of the real answer. Prefer an
    explicit "Answer:"/"Correct choice:" marker (searched from the end,
    since the model may repeat the choices earlier in its reasoning too);
    fall back to the LAST digit in the text, since the real pick comes
    after the reasoning, not before it.
    """
    matches = list(ANSWER_MARKER_RE.finditer(text))
    if matches:
        return int(matches[-1].group(1))
    last_digit = None
    for ch in text:
        if ch.isdigit():
            last_digit = int(ch)
    return last_digit


def build_causalprobe_items(path, mode, source="causalprobe2026-e"):
    template = CAUSALPROBE_PROMPT if mode == "cot" else CAUSALPROBE_PROMPT_VANILLA
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    items = []
    for it in data:
        items.append({
            "source": source,
            "id": it["id"],
            "prompt": template.format(**it),
            "gold": int(it["answer"]),
        })
    return items


def build_comparison_items(kind, n, seed, mode):
    rng = random.Random(seed)
    items = []
    if kind == "copa":
        template = COPA_PROMPT if mode == "cot" else COPA_PROMPT_VANILLA
        with open(os.path.join(REPO_ROOT, "benchmarks", "copa.json"), encoding="utf-8") as f:
            data = json.load(f)
        sample = rng.sample(data, min(n, len(data)))
        for it in sample:
            items.append({
                "source": "copa",
                "id": it["id"],
                "prompt": template.format(
                    context=it["context"], asks_for=it["asks-for"],
                    choice_0=it["choice_0"], choice_1=it["choice_1"]),
                "gold": int(it["answer"]),
            })
    elif kind == "ecare":
        template = ECARE_PROMPT if mode == "cot" else ECARE_PROMPT_VANILLA
        data = load_jsonl(os.path.join(REPO_ROOT, "benchmarks", "e-care.jsonl"))
        sample = rng.sample(data, min(n, len(data)))
        for it in sample:
            items.append({
                "source": "ecare",
                "id": it["index"],
                "prompt": template.format(
                    premise=it["premise"], ask_for=it["ask-for"],
                    hypothesis1=it["hypothesis1"], hypothesis2=it["hypothesis2"]),
                "gold": int(it["label"]),
            })
    else:
        raise ValueError(f"Unknown comparison set: {kind}")
    return items


def run_one(label, provider, model, item, max_tokens, retries):
    try:
        raw = call_llm(item["prompt"], max_tokens=max_tokens, temperature=0.0,
                        retries=retries, provider=provider, model=model)
    except LLMError as e:
        return {**item, "model": label, "raw_output": None, "predicted": None,
                "correct": False, "error": str(e)}
    pred = extract_answer_digit(raw)
    correct = (pred == item["gold"]) if pred is not None else False
    return {**item, "model": label, "raw_output": raw, "predicted": pred, "correct": correct}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(
        REPO_ROOT, "benchmarks", "CausalProbe2026", "CausalProbe2026-E.json"))
    ap.add_argument("--mode", choices=["cot", "vanilla"], default="cot",
                     help="cot = 'let's think step-by-step' (default); vanilla = 'pick one "
                          "choice and do not explain', matching the paper's own two prompt "
                          "styles")
    ap.add_argument("--comparison", choices=["copa", "ecare", "none"], default="copa")
    ap.add_argument("--comparison-n", type=int, default=None,
                     help="defaults to matching the fresh dataset's size")
    ap.add_argument("--model", action="append", required=True,
                     help="label:provider:model, repeatable, e.g. gpt-5.4-nano:openrouter:openai/gpt-5.4-nano "
                          "(closed-weight) or llama3.2-3b:ollama:llama3.2:3b (open-weight)")
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--source-name", default="causalprobe2026-e",
                     help="label stored for the fresh dataset's items (e.g. causalprobe2026-h for "
                          "CausalProbe2026-H); use a separate --out-dir so earlier results are not overwritten")
    ap.add_argument("--prompt-suffix", default="",
                     help="text appended to every prompt (e.g. to force a final 'Final answer: N' "
                          "line); use a distinct model label so results are saved separately "
                          "from the standard-prompt runs")
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "results"))
    ap.add_argument("--smoke-test", action="store_true",
                     help="just confirm each --model's provider/model string works with one "
                          "cheap call, then exit -- run before the full batch to avoid "
                          "burning the whole run on a bad model name")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    models = []
    for spec in args.model:
        label, provider, model = spec.split(":", 2)
        models.append((label, provider, model))

    if args.smoke_test:
        ok = True
        for label, provider, model in models:
            try:
                r = call_llm("Reply with exactly one word: OK", max_tokens=20,
                             provider=provider, model=model, retries=1)
                print(f"  {label} ({provider}/{model}): SUCCESS -> {r!r}", flush=True)
            except LLMError as e:
                ok = False
                print(f"  {label} ({provider}/{model}): FAILED -> {e}", flush=True)
        sys.exit(0 if ok else 1)

    fresh_items = build_causalprobe_items(args.dataset, args.mode, args.source_name)
    comparison_items = []
    if args.comparison != "none":
        n = args.comparison_n or len(fresh_items)
        comparison_items = build_comparison_items(args.comparison, n, args.seed, args.mode)

    if args.prompt_suffix:
        for it in fresh_items + comparison_items:
            it["prompt"] += args.prompt_suffix

    print(f"Mode: {args.mode} | Fresh set: {len(fresh_items)} items | Comparison "
          f"({args.comparison}): {len(comparison_items)} items", flush=True)

    for label, provider, model in models:
        all_items = fresh_items + comparison_items
        print(f"\n=== {label} ({provider}/{model}), {args.mode} — {len(all_items)} calls ===",
              flush=True)
        start = time.monotonic()
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_one, label, provider, model, item,
                                    args.max_tokens, args.retries): item for item in all_items}
            done = 0
            for fut in as_completed(futures):
                results.append(fut.result())
                done += 1
                if done % 25 == 0 or done == len(all_items):
                    print(f"  {done}/{len(all_items)} done", flush=True)

        elapsed = time.monotonic() - start
        by_source = {}
        for r in results:
            by_source.setdefault(r["source"], []).append(r)

        out_path = os.path.join(args.out_dir, f"{label}_{args.mode}_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"  Finished in {elapsed:.0f}s -> {out_path}", flush=True)
        for source, items in by_source.items():
            errors = sum(1 for r in items if r.get("error"))
            acc = sum(1 for r in items if r["correct"]) / len(items)
            print(f"  {source}: accuracy={acc:.1%} ({sum(1 for r in items if r['correct'])}/{len(items)}), "
                  f"errors={errors}", flush=True)

        if "causalprobe2026-e" in by_source and args.comparison != "none" and args.comparison in by_source:
            fresh_acc = sum(1 for r in by_source["causalprobe2026-e"] if r["correct"]) / len(by_source["causalprobe2026-e"])
            comp_acc = sum(1 for r in by_source[args.comparison] if r["correct"]) / len(by_source[args.comparison])
            print(f"  Accuracy drop (comparison -> fresh): {comp_acc:.1%} -> {fresh_acc:.1%} "
                  f"({(comp_acc - fresh_acc) * 100:+.1f}pp)", flush=True)


if __name__ == "__main__":
    main()
