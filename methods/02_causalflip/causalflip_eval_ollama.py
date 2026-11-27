"""
causalflip_eval_ollama.py
========================

Zero-shot ("no-CoT") causal-judgment evaluation of LOCAL Ollama models on the
CausalFlip benchmark (confounder / chain / collider).

Project constraint this script respects: NO fine-tuning, NO retraining, NO
access to model internal weights/logits, and NO RAG. Every model is queried
purely as a black box through Ollama's HTTP API (the same way a person would
chat with it), and we only look at the text it returns. This mirrors the
"naive pretraining strategy" baseline in the CausalFlip paper (Table 1-3,
first row), generalized across multiple open-weight models pulled locally
via Ollama instead of a single HF model.

Prerequisites
-------------
1. Ollama installed and running locally: https://ollama.com
   Start the server (if not already running as a service):
       ollama serve
2. Pull every model tag you want to test, e.g.:
       ollama pull llama3.2:3b
       ollama pull qwen2.5:3b
       ollama pull gemma2:2b
   (Tag names must match what `ollama list` shows on your machine.)
3. Python deps: requests, pandas, and (optional, for a progress bar) tqdm.
       pip install requests pandas tqdm
   These are far lighter than the torch/transformers/peft stack used by
   noCoT.py / explicitCoT.py / implicitCR.py -- this script does not import
   torch at all.

How to run
----------
Evaluate two models on all three sub-datasets (default split = "full", i.e.
the full paired dataset -- both Q1 and Q2 directions for every pair, 2000
questions per structure; no train/test split concept applies since nothing
is trained here):

    python causalflip_eval_ollama.py --models llama3.2:3b qwen2.5:3b

Only one sub-dataset:

    python causalflip_eval_ollama.py --models llama3.2:3b --datasets confounder

Use the pre-built 1000-row test_<name>.csv split instead (the same protocol
used for the "naive pretraining" / "no-CoT" rows in the paper's tables):

    python causalflip_eval_ollama.py --models llama3.2:3b --split test

Quick smoke test on the first 20 questions per dataset before committing to
a long run:

    python causalflip_eval_ollama.py --models llama3.2:3b --limit 20

Show all options:

    python causalflip_eval_ollama.py --help

Resuming
--------
Every (model, dataset) pair writes its raw per-question predictions to
<output-dir>/raw_<model>_<dataset>_<split>.csv, flushed every
--checkpoint-every rows. If you stop the run (or it crashes) and start it
again with the same arguments, already-answered rows are skipped and only
the remaining ones are queried -- useful because a full sweep across many
models x 3000 questions on a laptop can take a long time.

Outputs
-------
<output-dir>/raw_<model>_<dataset>_<split>.csv         one row per question
<output-dir>/summary.csv                                overall accuracy per (model, dataset)
<output-dir>/summary_by_classification.csv              accuracy per (model, dataset, B_D/B_A/O_D/O_A)

summary.csv columns match the paper's table layout: model, dataset, split,
accuracy, correct, total, valid_yes_no -- plus a pair-level metric:
pair_accuracy, pairs_both_correct, pairs_total. pair_accuracy is the
fraction of pairs (grouped by the "pair" id) where the model answered
BOTH questions correctly. On the "full" split every pair contributes its
Q1 and Q2 rows, so this is a much stricter test of genuine causal-direction
understanding than plain per-question accuracy (which a model can inflate
with a constant Yes/No guess, since Q1/Q2 gold labels are always opposite).
On the "test" split each pair has only one row, so pair_accuracy there is
identical to accuracy.
"""

import argparse
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import pandas as pd
import requests

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional, fall back to a no-op progress bar
    def tqdm(iterable, **kwargs):
        return iterable


SYSTEM_PROMPT = (
    "You are a chatbot who determine causal relationship in a question, follow the user's format instructions exactly"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

DATASET_FILES = {
    "confounder": (
        os.path.join(DATA_DIR, "Causal_Pairs_Confounder.csv"),
        os.path.join(DATA_DIR, "test_confounder.csv"),
    ),
    "chain": (
        os.path.join(DATA_DIR, "Causal_Pairs_Chain.csv"),
        os.path.join(DATA_DIR, "test_chain.csv"),
    ),
    "collider": (
        os.path.join(DATA_DIR, "Causal_Pairs_Collider.csv"),
        os.path.join(DATA_DIR, "test_collider.csv"),
    ),
}

FINAL_TAG_RE = re.compile(r"<final_answer>", re.IGNORECASE)
YES_NO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)

# Models that cannot fully disable their internal reasoning pass via the Ollama
# `think` API field -- they were trained to always emit a <think> block before
# answering, unlike hybrid models such as Qwen3/GPT-OSS which can skip it on
# request. For these, --think false still gets sent (harmless) but the model
# reasons anyway, so instead of fighting that we just give it a much bigger
# token budget by default.
REASONING_FORCED_MODELS = ("deepseek-r1",)
REASONING_FORCED_NUM_PREDICT = 820
DEFAULT_NUM_PREDICT = 64


def resolve_num_predict(model: str, requested: Optional[int]) -> int:
    """Pick the num_predict to use for this model. An explicit --num-predict is
    always honored. Otherwise, known reasoning-forced models (see
    REASONING_FORCED_MODELS) get a much larger default budget so they have room
    to finish their forced reasoning pass and still reach a Yes/No answer;
    everything else keeps the plain default."""
    if requested is not None:
        return requested
    name = model.lower()
    if any(tag in name for tag in REASONING_FORCED_MODELS):
        return REASONING_FORCED_NUM_PREDICT
    return DEFAULT_NUM_PREDICT


@dataclass
class RunConfig:
    models: List[str] = field(default_factory=list)
    datasets: List[str] = field(default_factory=lambda: ["confounder", "chain", "collider"])
    split: str = "full"
    ollama_host: str = "http://localhost:11434"
    temperature: float = 0.0
    num_predict: Optional[int] = None
    seed: Optional[int] = None
    timeout: int = 120
    max_retries: int = 3
    sleep_between_calls: float = 0.0
    concurrency: int = 1
    limit: Optional[int] = None
    pairs_per_class: Optional[int] = None
    checkpoint_every: int = 10
    output_dir: str = os.path.join(BASE_DIR, "causalflip_ollama_results")
    think: str = "false"


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Zero-shot no-CoT causal-judgment evaluation of local Ollama models on "
            "CausalFlip. No fine-tuning / no weight access / no RAG -- pure black-box prompting."
        )
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Ollama model tags to evaluate, e.g. --models llama3.2:3b qwen2.5:3b gemma2:2b",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["confounder", "chain", "collider"],
        choices=["confounder", "chain", "collider"],
    )
    parser.add_argument(
        "--split",
        choices=["test", "full"],
        default="full",
        help=(
            "'full' (default) = both Q1+Q2 directions from Causal_Pairs_<Name>.csv, "
            "2000 questions (no train/test split matters here since nothing is "
            "trained); enables the pair_accuracy metric. 'test' = existing 1000-row "
            "test_<name>.csv (same protocol as the paper's naive-pretraining / "
            "no-CoT rows)."
        ),
    )
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--num-predict",
        type=int,
        default=None,
        help=(
            "max tokens the model may generate. Default: 64, EXCEPT for known "
            "reasoning-forced models (currently: deepseek-r1) which cannot fully skip "
            "their internal <think> pass via --think -- those default to 768 "
            "automatically so they have room to finish reasoning and still emit an "
            "answer. Pass this flag explicitly to override either default."
        ),
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=120, help="per-request timeout in seconds")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--sleep-between-calls", type=float, default=0.0, help="seconds to sleep after each request")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help=(
            "number of questions to send to Ollama in parallel for a given (model, dataset). "
            "Default 1 = sequential, same as before. Ollama itself can process several requests "
            "at once against one loaded model (see the server's OLLAMA_NUM_PARALLEL env var, "
            "default 4) so raising this (e.g. 4) can noticeably speed up a run without touching "
            "the server config, as long as your GPU/VRAM has headroom. Retries/backoff on a "
            "failed request still happen per-request inside each worker."
        ),
    )
    parser.add_argument("--limit", type=int, default=None, help="cap rows per dataset, for a quick smoke test")
    parser.add_argument(
        "--pairs-per-class",
        type=int,
        default=None,
        help=(
            "evaluate a balanced subset: N pairs drawn from each Classification (B_D/B_A/O_D/O_A) "
            "per dataset, both questions of each pair (seed 0, so every model gets the same "
            "subset). 25 = 10%% of the full data (100 pairs, 200 questions per dataset). Output "
            "files and summary rows are labelled '<split>-<N>ppc', so they never mix with a "
            "full run."
        ),
    )
    parser.add_argument("--checkpoint-every", type=int, default=10, help="flush raw predictions to disk every N rows")
    parser.add_argument("--output-dir", default=os.path.join(BASE_DIR, "causalflip_ollama_results"))
    parser.add_argument(
        "--think",
        default="false",
        choices=["false", "true", "low", "medium", "high"],
        help=(
            "Ollama 'think' request parameter. Default 'false' DISABLES reasoning mode -- "
            "important for reasoning-native models (deepseek-r1, gpt-oss, qwen3-thinking, etc.) "
            "which think by default and will otherwise burn the whole --num-predict budget on "
            "an internal <think> trace, returning an EMPTY message.content (0 valid answers) "
            "instead of a short <FINAL_ANSWER>. Keeping it false also matches the no-CoT protocol "
            "this script is measuring. Set true/low/medium/high only if you deliberately want the "
            "model to reason -- then also raise --num-predict a lot (500-2000+)."
        ),
    )
    args = parser.parse_args()

    return RunConfig(
        models=args.models,
        datasets=args.datasets,
        split=args.split,
        ollama_host=args.ollama_host,
        temperature=args.temperature,
        num_predict=args.num_predict,
        seed=args.seed,
        timeout=args.timeout,
        max_retries=args.max_retries,
        sleep_between_calls=args.sleep_between_calls,
        concurrency=args.concurrency,
        limit=args.limit,
        pairs_per_class=args.pairs_per_class,
        checkpoint_every=args.checkpoint_every,
        output_dir=args.output_dir,
        think=args.think,
    )


def think_payload_value(think_arg: str):
    """Ollama's /api/chat 'think' field: true/false as real booleans, or a literal
    'low'/'medium'/'high' string for models (e.g. gpt-oss) that use effort levels."""
    if think_arg in ("true", "false"):
        return think_arg == "true"
    return think_arg


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def build_messages(causal_relation: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question: {causal_relation}\n"
                "When you are ready to give your final answer, output exactly one line that begins with the token <FINAL_ANSWER> "
                "followed by exactly one token: Yes or No, indicating whether the causal relationship described in the question exists.\n"
                "The correct format is:\n"
                "<FINAL_ANSWER> Yes\n"
                "or\n"
                "<FINAL_ANSWER> No\n"
                "Do not add any explanations, punctuation, spaces, or text before or after this line. "
            ),
        },
    ]


def parse_final_answer(text: str) -> Optional[str]:
    """Mirrors the marker-based parsing used by the project’s no-CoT evaluation
    scripts, but on plain decoded text (Ollama returns text, not token ids)."""
    if not text:
        return None
    m = FINAL_TAG_RE.search(text)
    if m:
        tail = text[m.end():]
        m2 = YES_NO_RE.search(tail)
        if m2:
            return m2.group(1).capitalize()
    # Fallback: some small/instruction-weak models ignore the marker format.
    # Take the LAST standalone Yes/No mentioned anywhere in the response.
    matches = YES_NO_RE.findall(text)
    if matches:
        return matches[-1].capitalize()
    return None


def list_local_models(host: str) -> Set[str]:
    try:
        r = requests.get(f"{host.rstrip('/')}/api/tags", timeout=10)
        r.raise_for_status()
        return {m.get("name", "") for m in r.json().get("models", [])}
    except Exception as e:
        print(f"[WARN] Could not reach Ollama at {host} ({e}). Is `ollama serve` running?")
        return set()


def call_ollama_chat(
    host: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    num_predict: int,
    seed: Optional[int],
    timeout: int,
    max_retries: int,
    think=False,
) -> str:
    url = f"{host.rstrip('/')}/api/chat"
    options: Dict[str, Any] = {"temperature": temperature, "num_predict": num_predict}
    if seed is not None:
        options["seed"] = seed
    payload = {"model": model, "messages": messages, "stream": False, "options": options}
    if think is not None:
        payload["think"] = think

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("message", {}) or {}
            content = (msg.get("content", "") or "").strip()
            if content:
                return content
            # Reasoning models put their trace in a separate 'thinking' field and can
            # leave 'content' empty if generation is cut off (or 'think' isn't fully
            # honored by that model/version). Fall back to it so we at least have text
            # to search for a Yes/No, and so raw_response isn't silently blank.
            thinking = (msg.get("thinking", "") or "").strip()
            return thinking
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"Ollama call failed after {max_retries} attempts (model={model}): {last_err}")


def select_pairs(df: pd.DataFrame, pairs_per_class: Optional[int], seed: int = 0) -> pd.DataFrame:
    """Balanced subset for --pairs-per-class: N pair ids drawn from each Classification,
    keeping every row (Q1 and Q2) of a drawn pair. The CSVs are sorted by class, so
    taking the first rows (--limit) would give only B_D pairs."""
    if not pairs_per_class:
        return df
    rng = random.Random(seed)
    keep = set()
    for _, grp in df.groupby("Classification"):
        pair_ids = sorted(grp["pair"].unique())
        keep.update(rng.sample(pair_ids, min(pairs_per_class, len(pair_ids))))
    return df[df["pair"].isin(keep)].reset_index(drop=True)


def load_eval_rows(dataset: str, split: str) -> pd.DataFrame:
    full_csv, test_csv = DATASET_FILES[dataset]
    if split == "test":
        df = pd.read_csv(test_csv)
        df = df[["data", "label", "X", "Y", "Z", "Classification"]].copy()
        df.insert(0, "qtype", "test_split")
        df.insert(0, "pair", range(1, len(df) + 1))
        return df.reset_index(drop=True)

    raw = pd.read_csv(full_csv)
    rows = []
    for _, r in raw.iterrows():
        rows.append(
            {
                "pair": r["Pair"], "qtype": "Q1", "data": r["Causal_Relation_1"], "label": r["Conclusion_1"],
                "X": r["X"], "Y": r["Y"], "Z": r["Z"], "Classification": r["Classification"],
            }
        )
        rows.append(
            {
                "pair": r["Pair"], "qtype": "Q2", "data": r["Causal_Relation_2"], "label": r["Conclusion_2"],
                "X": r["X"], "Y": r["Y"], "Z": r["Z"], "Classification": r["Classification"],
            }
        )
    return pd.DataFrame(rows).reset_index(drop=True)


def run_eval_for_model_dataset(cfg: RunConfig, model: str, dataset: str, df: pd.DataFrame, raw_out_path: str) -> pd.DataFrame:
    effective_num_predict = resolve_num_predict(model, cfg.num_predict)
    if effective_num_predict != DEFAULT_NUM_PREDICT:
        print(
            f"[INFO] {model}: using num_predict={effective_num_predict} "
            f"(auto-raised for a reasoning-forced model; pass --num-predict to override)"
        )

    done_idx: Set[int] = set()
    records: List[Dict[str, Any]] = []
    if os.path.exists(raw_out_path):
        prev = pd.read_csv(raw_out_path)
        if "row_idx" in prev.columns:
            prev["raw_response"] = prev["raw_response"].fillna("")
            prev["pred"] = prev["pred"].fillna("")
            # Only trust a prior row as "done" if it actually produced a valid
            # Yes/No answer. A row that came back empty, or with only a truncated
            # reasoning trace and no parseable answer (e.g. a reasoning model that
            # burned its token budget thinking), is retried instead -- this matters
            # right after raising --num-predict for a model that was previously cut
            # off mid-thought.
            completed_mask = prev["pred"].isin(["Yes", "No"])
            done_idx = set(prev.loc[completed_mask, "row_idx"].tolist())
            records = prev.loc[completed_mask].to_dict("records")

    total_rows = len(df) if cfg.limit is None else min(cfg.limit, len(df))
    pending = [i for i in range(total_rows) if i not in done_idx]

    def process_row(i: int) -> Dict[str, Any]:
        row = df.iloc[i]
        messages = build_messages(row["data"])
        try:
            raw_text = call_ollama_chat(
                cfg.ollama_host, model, messages, cfg.temperature, effective_num_predict,
                cfg.seed, cfg.timeout, cfg.max_retries, think=think_payload_value(cfg.think),
            )
        except Exception as e:
            print(f"[ERROR] row {i} ({model}/{dataset}): {e}")
            raw_text = ""
        pred = parse_final_answer(raw_text)
        correct = int(pred == row["label"]) if pred is not None else 0
        if cfg.sleep_between_calls > 0:
            time.sleep(cfg.sleep_between_calls)
        return {
            "row_idx": i, "pair": row["pair"], "qtype": row["qtype"], "Classification": row["Classification"],
            "X": row["X"], "Y": row["Y"], "Z": row["Z"], "question": row["data"], "gold": row["label"],
            "raw_response": raw_text, "pred": pred if pred is not None else "", "correct": correct,
        }

    checkpoint_lock = threading.Lock()

    def checkpoint_if_due() -> None:
        with checkpoint_lock:
            if len(records) % cfg.checkpoint_every == 0:
                pd.DataFrame(records).sort_values("row_idx").to_csv(raw_out_path, index=False)

    if cfg.concurrency <= 1:
        for i in tqdm(pending, desc=f"{model} | {dataset} | {cfg.split}"):
            records.append(process_row(i))
            checkpoint_if_due()
    else:
        # Fire several questions at Ollama in parallel. This is safe against the
        # HTTP API itself (each call is an independent request/thread) -- the only
        # shared state is `records` and the checkpoint file, both guarded by
        # checkpoint_lock. Row order within the CSV is restored at the end via
        # sort_values("row_idx"), so completion order here doesn't matter.
        with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            futures = [pool.submit(process_row, i) for i in pending]
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"{model} | {dataset} | {cfg.split}"):
                with checkpoint_lock:
                    records.append(future.result())
                checkpoint_if_due()

    out_df = pd.DataFrame(records).sort_values("row_idx").reset_index(drop=True)
    out_df.to_csv(raw_out_path, index=False)
    return out_df


def pair_accuracy_stats(records_df: pd.DataFrame) -> Dict[str, Any]:
    """Stricter pair-level metric: a pair counts as correct only if the model
    answered EVERY row sharing that "pair" id correctly (both Q1 and Q2 on the
    "full" split). Since Q1/Q2 gold labels are always opposite, this can't be
    inflated by a constant Yes/No guess the way plain per-question accuracy can."""
    if records_df.empty:
        return {"pair_accuracy": 0.0, "pairs_both_correct": 0, "pairs_total": 0}
    per_pair = records_df.groupby("pair")["correct"].agg(["sum", "count"])
    both_correct = int((per_pair["sum"] == per_pair["count"]).sum())
    pairs_total = len(per_pair)
    return {
        "pair_accuracy": round(both_correct / pairs_total, 4) if pairs_total else 0.0,
        "pairs_both_correct": both_correct,
        "pairs_total": pairs_total,
    }


def summarize(records_df: pd.DataFrame, model: str, dataset: str, split: str) -> Dict[str, Any]:
    total = len(records_df)
    valid = int(records_df["pred"].isin(["Yes", "No"]).sum()) if total else 0
    correct = int(records_df["correct"].sum()) if total else 0
    acc = correct / total if total else 0.0
    return {
        "model": model, "dataset": dataset, "split": split,
        "accuracy": round(acc, 4), "correct": correct, "total": total, "valid_yes_no": valid,
        **pair_accuracy_stats(records_df),
    }


def upsert_rows(existing: List[Dict[str, Any]], new_row: Dict[str, Any], key_fields: List[str]) -> List[Dict[str, Any]]:
    def matches(r: Dict[str, Any]) -> bool:
        return all(r.get(k) == new_row.get(k) for k in key_fields)

    filtered = [r for r in existing if not matches(r)]
    filtered.append(new_row)
    return filtered


def main() -> None:
    cfg = parse_args()
    os.makedirs(cfg.output_dir, exist_ok=True)

    available = list_local_models(cfg.ollama_host)
    if available:
        missing = [m for m in cfg.models if m not in available]
        if missing:
            print(f"[WARN] These model tags were not found via `ollama list`: {missing}")
            print(f"       Available locally: {sorted(available)}")
            print("       Pull them first (ollama pull <tag>) or check the exact tag name.")

    summary_path = os.path.join(cfg.output_dir, "summary.csv")
    breakdown_path = os.path.join(cfg.output_dir, "summary_by_classification.csv")
    summary_rows = pd.read_csv(summary_path).to_dict("records") if os.path.exists(summary_path) else []
    breakdown_rows = pd.read_csv(breakdown_path).to_dict("records") if os.path.exists(breakdown_path) else []

    # Model is the outer loop and dataset the inner loop on purpose: Ollama keeps
    # only a limited number of models resident in VRAM (see OLLAMA_MAX_LOADED_MODELS)
    # and unloads/reloads on a model switch. Finishing every dataset for one model
    # before moving to the next means each model is loaded once per run instead of
    # once per dataset, which avoids repeated swap overhead when evaluating several
    # models back to back.
    dataset_dfs = {
        dataset: select_pairs(load_eval_rows(dataset, cfg.split), cfg.pairs_per_class)
        for dataset in cfg.datasets
    }
    if cfg.pairs_per_class:
        # From here on the split name only labels outputs (raw file names, summary rows),
        # so a subset run never resumes into, or overwrites, a full run's results.
        cfg.split = f"{cfg.split}-{cfg.pairs_per_class}ppc"
    for model in cfg.models:
        for dataset in cfg.datasets:
            df = dataset_dfs[dataset]
            raw_out_path = os.path.join(cfg.output_dir, f"raw_{sanitize(model)}_{dataset}_{cfg.split}.csv")
            n = len(df) if cfg.limit is None else min(cfg.limit, len(df))
            print(f"\n=== Evaluating model={model} dataset={dataset} split={cfg.split} (n={n}) ===")

            records_df = run_eval_for_model_dataset(cfg, model, dataset, df, raw_out_path)
            summary = summarize(records_df, model, dataset, cfg.split)
            print(
                f"  -> accuracy={summary['accuracy']:.4f}  "
                f"correct={summary['correct']}/{summary['total']}  "
                f"valid={summary['valid_yes_no']}/{summary['total']}  "
                f"pair_accuracy={summary['pair_accuracy']:.4f} "
                f"({summary['pairs_both_correct']}/{summary['pairs_total']} pairs)"
            )

            summary_rows = upsert_rows(summary_rows, summary, key_fields=["model", "dataset", "split"])
            pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

            for cls, grp in records_df.groupby("Classification"):
                total_c = len(grp)
                correct_c = int(grp["correct"].sum())
                row = {
                    "model": model, "dataset": dataset, "split": cfg.split, "Classification": cls,
                    "accuracy": round(correct_c / total_c, 4) if total_c else 0.0,
                    "correct": correct_c, "total": total_c,
                    **pair_accuracy_stats(grp),
                }
                breakdown_rows = upsert_rows(
                    breakdown_rows, row, key_fields=["model", "dataset", "split", "Classification"]
                )
            pd.DataFrame(breakdown_rows).to_csv(breakdown_path, index=False)

    print("\n=== Summary across all models/datasets evaluated so far ===")
    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        print(summary_df.sort_values(["dataset", "model"]).to_string(index=False))
    print(f"\nFull results in: {cfg.output_dir}/")


if __name__ == "__main__":
    main()
