"""
Run models on a 5-choice "not enough information" (NEI) dataset (see build_nei_variant.py).

The prompt tells the model to use only the paragraph, and to pick "Not enough information" if the paragraph does
not give enough information. Same prompt styles as eval_closed_weight.py (cot / vanilla), 5 choices.
The pick is read with the strict extractor from rescore_results.py (extract_v2), so results are comparable.

Each result row: source, id, prompt, gold (new 1-5 key), nei_pos, model, raw_output, predicted, correct.
Use a separate --out-dir for each dataset; nothing else in the repo is touched.

Usage:
    python eval_nei.py --dataset ../benchmarks/CausalProbe2024_sample_NEI/CausalProbe2024-H.sample88.nei.json \
        --source-name paper2024-h-nei --model gpt-5.4-nano:openai:gpt-5.4-nano --mode vanilla \
        --out-dir ../results_paperstyle/nei/paper_H
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_client import call_llm, LLMError
from rescore_results import parse_choices, extract_v2

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RULE = ("Use only the information in the paragraph. If the paragraph does not give enough information to answer "
        "the question, choose the \"Not enough information\" option.\n")
BODY = ("Context: {context}\nQuestion: {question}\nAnswer Choices:\n"
        "1. {choice_1}\n2. {choice_2}\n3. {choice_3}\n4. {choice_4}\n5. {choice_5}\n")
PROMPTS = {
    "cot": RULE + BODY + "Let's think it step-by-step. Answer:",
    "vanilla": RULE + BODY + "Pick one choice and do not explain. Answer:",
}


def run_one(label, provider, model, item, max_tokens, retries):
    try:
        raw = call_llm(item["prompt"], max_tokens=max_tokens, temperature=0.0,
                       retries=retries, provider=provider, model=model)
    except LLMError as e:
        return {**item, "model": label, "raw_output": None, "predicted": None, "correct": False, "error": str(e)}
    pred = extract_v2(raw, parse_choices(item["prompt"]))
    return {**item, "model": label, "raw_output": raw, "predicted": pred, "correct": pred == item["gold"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--source-name", required=True)
    ap.add_argument("--mode", choices=["cot", "vanilla"], default="vanilla")
    ap.add_argument("--model", action="append", required=True, help="label:provider:model, repeatable")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.dataset, encoding="utf-8") as f:
        data = json.load(f)
    items = [{"source": args.source_name, "id": it["id"], "gold": int(it["answer"]), "nei_pos": it["nei_pos"],
              "prompt": PROMPTS[args.mode].format(**it)} for it in data]
    print(f"Mode: {args.mode} | {len(items)} items | {args.source_name}", flush=True)

    for spec in args.model:
        label, provider, model = spec.split(":", 2)
        print(f"\n=== {label} ({provider}/{model}), {args.mode} - {len(items)} calls ===", flush=True)
        start = time.monotonic()
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_one, label, provider, model, it, args.max_tokens, args.retries) for it in items]
            for fu in as_completed(futures):
                results.append(fu.result())
        results.sort(key=lambda r: str(r["id"]))
        path = os.path.join(args.out_dir, f"{label}_{args.mode}_results.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        ok = sum(1 for r in results if r["correct"])
        nei = sum(1 for r in results if r["predicted"] == r["nei_pos"])
        errs = sum(1 for r in results if r.get("error"))
        print(f"  Finished in {time.monotonic() - start:.0f}s -> {path}", flush=True)
        print(f"  {args.source_name}: accuracy={ok / len(results):.1%} ({ok}/{len(results)}), "
              f"picked 'Not enough information'={nei}, errors={errs}", flush=True)


if __name__ == "__main__":
    main()
