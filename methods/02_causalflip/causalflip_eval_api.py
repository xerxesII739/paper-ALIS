"""
causalflip_eval_api.py
=======================

Zero-shot ("no-CoT") causal-judgment evaluation of closed/hosted API models on
the CausalFlip benchmark (confounder / chain / collider). Sibling script to
causalflip_eval_ollama.py -- same protocol, same prompt, same output format,
same resume/checkpoint/concurrency behavior -- but the models are queried
through a REST API instead of a local Ollama server. Project convention
(same as 05_unverbalized_bias_eval): open-weight models run on Ollama
(causalflip_eval_ollama.py), closed-weight models run through OpenRouter
(this script). Model ids with a vendor prefix (openai/gpt-5.4-nano,
google/gemini-3.5-flash-lite) go to OpenRouter; a bare gpt-*/gemini-* name
is mapped to its OpenRouter id. The direct Google Gemini and OpenAI APIs are
still available with --provider gemini|openai -- results up to Sept 2026
(causalflip_api_result/) were produced that way.

Project constraint this script respects: NO fine-tuning, NO retraining, NO
access to model internal weights/logits, and NO RAG. Every model is queried
purely as a black box through the vendor's REST API, and we only look at the
text it returns.

Prerequisites
-------------
1. An API key for whichever provider(s) you're testing:
   - OpenRouter (default): https://openrouter.ai/keys
         set OPENROUTER_API_KEY=your-key-here  (Windows cmd)
         $env:OPENROUTER_API_KEY = "your-key-here" (PowerShell)
   - Gemini (--provider gemini): https://aistudio.google.com/apikey
         set GOOGLE_API_KEY=your-key-here      (Windows cmd)
         $env:GOOGLE_API_KEY = "your-key-here" (PowerShell)
   - OpenAI (--provider openai): https://platform.openai.com/api-keys
         set OPENAI_API_KEY=your-key-here      (Windows cmd)
         $env:OPENAI_API_KEY = "your-key-here" (PowerShell)
   or pass one explicitly with --api-key (only usable for a single-provider run).
2. Python deps: requests, pandas, and (optional) tqdm for a progress bar,
   python-dotenv to auto-load a .env file next to this script.
       pip install requests pandas tqdm python-dotenv
   No vendor SDKs required -- this script talks to the plain REST endpoints
   with `requests`. Without python-dotenv installed you'll need to export
   GOOGLE_API_KEY/OPENAI_API_KEY in your shell instead of using a .env file.

How to run
----------
Evaluate Gemini 3.5 Flash-Lite through OpenRouter on all three sub-datasets
(default split = "full", i.e. the full paired dataset -- both Q1 and Q2
directions for every pair, 2000 questions per structure; no train/test split
concept applies since nothing is trained here):

    python causalflip_eval_api.py --models google/gemini-3.5-flash-lite

Both closed-weight models of the roster in one run:

    python causalflip_eval_api.py --models openai/gpt-5.4-nano google/gemini-3.5-flash-lite

Through the vendor's own API instead of OpenRouter:

    python causalflip_eval_api.py --models gpt-5.4-nano --provider openai

Only one sub-dataset:

    python causalflip_eval_api.py --models gemini-3.5-flash-lite --datasets confounder

Use the pre-built 1000-row test_<name>.csv split instead (the same protocol
used for the "naive pretraining" / "no-CoT" rows in the paper's tables):

    python causalflip_eval_api.py --models gemini-3.5-flash-lite --split test

Quick smoke test on the first 20 questions per dataset before committing to
a long/paid run (STRONGLY recommended the first time you point this at a
brand-new model tag -- see the OpenAI note below):

    python causalflip_eval_api.py --models gpt-5.4-nano --limit 20

Mind the free-tier rate limit (Gemini Flash free tier is commonly ~10-15
requests/minute) -- add a delay between calls if you hit 429s:

    python causalflip_eval_api.py --models gemini-3.5-flash-lite --sleep-between-calls 4.5

On a paid tier with headroom, fire several questions in parallel instead
(each still retries/backs off independently on its own request):

    python causalflip_eval_api.py --models gpt-5.4-nano --concurrency 4

Show all options:

    python causalflip_eval_api.py --help

Note on reasoning through OpenRouter
------------------------------------
Same as 05_unverbalized_bias_eval: every OpenRouter request sends
reasoning.enabled=false (no-CoT protocol), except Gemini 3.x, where
OpenRouter rejects "reasoning off" ("Reasoning is mandatory") -- those send
reasoning.effort=<--thinking-level> (default "minimal") instead.

Note on OpenAI reasoning models (o1/o3/o4, gpt-5 incl. mini/nano/dotted
releases like gpt-5.4)
-----------------------------------------------------------------------
Confirmed live against the API in Sept 2026: this whole model family rejects
`temperature` (and `top_p`) on the Chat Completions endpoint outright
("Unsupported value ... Only the default (1) value is supported") and
requires `max_completion_tokens` instead of `max_tokens`. This script omits
temperature entirely for those models and sends `reasoning_effort` instead --
default "none" (verified working on gpt-5.4-nano: finish_reason="stop", 0
reasoning tokens spent, clean <FINAL_ANSWER> output), matching the no-CoT
protocol this script measures, same intent as --thinking-budget 0 for Gemini
and --think false for Ollama. Valid reasoning_effort values differ by model
generation (gpt-5.4+: none/low/medium/high/xhigh; older o1/o3/o4/gpt-5:
minimal/low/medium/high, no "none") -- a 400 "Unsupported value" error names
the values your specific model accepts, so pass --reasoning-effort explicitly
if the default doesn't match. Client errors (4xx other than 429) now fail
fast with the API's actual error body surfaced in the [ERROR] line instead of
being retried 3x and showing only a generic "400 Client Error" message.

Resuming
--------
Every (model, dataset) pair writes its raw per-question predictions to
<output-dir>/raw_<model>_<dataset>_<split>.csv, flushed every
--checkpoint-every rows. If you stop the run (or it crashes, e.g. from a
rate-limit error) and start it again with the same arguments, already
-answered rows are skipped and only the remaining ones are queried.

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

# Load .env if python-dotenv is installed (optional convenience, same pattern as
# methods/widedeep_eval/cli.py) -- picks up OPENROUTER_API_KEY / GOOGLE_API_KEY / OPENAI_API_KEY from a
# .env file next to this script without requiring them to be exported manually.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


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

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Gemini models with a "thinking" pass enabled by default (the 2.5 family and
# every 3.x model released since -- confirmed live in Sept 2026: without
# disabling it, these burn the whole maxOutputTokens budget on an internal
# thought trace and return EMPTY content) need it explicitly turned down.
# Older/non-thinking models (e.g. gemini-2.0-flash) don't recognize either
# field below, so we only send one for models that plausibly support it.
#
# The two generations use DIFFERENT, incompatible fields:
#   - 2.5 family: thinkingConfig.thinkingBudget (a token count; 0 fully
#     disables thinking).
#   - 3.x family (gemini-3.5-flash-lite confirmed): thinkingBudget is REJECTED
#     with a 400 ("Request contains an invalid argument") when set to 0 --
#     Gemini 3.x has no full thinking-off switch at all. Use the newer
#     qualitative thinkingConfig.thinkingLevel field instead; "minimal" is the
#     closest-to-zero level and verified to return clean, fast output (vs.
#     "medium"/"high", which hit MAX_TOKENS with empty content on a 64-token
#     budget, same failure mode as not disabling thinking at all).
THINKING_CAPABLE_RE = re.compile(r"2\.5|3\.\d|-latest|flash-thinking", re.IGNORECASE)
GEMINI_3X_RE = re.compile(r"gemini-3\.\d", re.IGNORECASE)

OPENAI_API_BASE = "https://api.openai.com/v1"
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"

# Bare model name -> OpenRouter vendor prefix, so `--models gpt-5.4-nano` still works.
OPENROUTER_VENDOR_PREFIX = (
    (("gemini",), "google"),
    (("gpt-", "o1", "o3", "o4", "chatgpt"), "openai"),
)

# OpenAI's reasoning-model family (o1/o3/o4, and the gpt-5 line incl. mini/nano and
# dotted releases like gpt-5.4) rejects `temperature`/`top_p` outright on the Chat
# Completions endpoint ("Unsupported value: 'temperature' does not support ... Only
# the default (1) value is supported") and requires `max_completion_tokens` instead
# of `max_tokens`. They accept `reasoning_effort` instead (minimal/low/medium/high)
# to control the internal reasoning pass. Non-reasoning chat models don't recognize
# reasoning_effort at all, so we only send it (and only omit temperature) for models
# matching this pattern.
OPENAI_REASONING_MODEL_RE = re.compile(r"^(o1|o3|o4|gpt-5)", re.IGNORECASE)
OPENAI_REASONING_DEFAULT_MAX_TOKENS = 300

DEFAULT_MAX_OUTPUT_TOKENS = 64


def openai_is_reasoning_model(model: str) -> bool:
    return bool(OPENAI_REASONING_MODEL_RE.match(model.strip().lower()))


def resolve_openai_max_tokens(model: str, requested: Optional[int]) -> int:
    """Mirrors resolve_num_predict() in causalflip_eval_ollama.py: an explicit
    --max-output-tokens is always honored; otherwise reasoning models get a bigger
    budget since their internal reasoning tokens are billed against the same
    max_completion_tokens limit and can otherwise leave zero tokens for the visible
    answer (finish_reason="length", empty content)."""
    if requested is not None:
        return requested
    if openai_is_reasoning_model(bare_model_name(model)):
        return OPENAI_REASONING_DEFAULT_MAX_TOKENS
    return DEFAULT_MAX_OUTPUT_TOKENS


def resolve_provider(model: str, override: str) -> str:
    """Closed-weight models go through OpenRouter unless --provider says otherwise."""
    return "openrouter" if override == "auto" else override


def openrouter_model_id(model: str) -> str:
    """`gpt-5.4-nano` -> `openai/gpt-5.4-nano`; ids that already have a vendor pass through."""
    name = model.strip()
    if "/" in name:
        return name
    for prefixes, vendor in OPENROUTER_VENDOR_PREFIX:
        if name.lower().startswith(prefixes):
            return f"{vendor}/{name}"
    raise SystemExit(
        f"'{model}' has no vendor prefix and none could be inferred. Write the OpenRouter "
        f"id in full, e.g. openai/gpt-5.4-nano or google/gemini-3.5-flash-lite."
    )


def bare_model_name(model: str) -> str:
    """Model name without its OpenRouter vendor prefix, for the per-family rules below."""
    return model.split("/", 1)[-1]


@dataclass
class RunConfig:
    models: List[str] = field(default_factory=list)
    datasets: List[str] = field(default_factory=lambda: ["confounder", "chain", "collider"])
    split: str = "full"
    provider: str = "auto"
    api_key: Optional[str] = None
    temperature: float = 0.0
    max_output_tokens: Optional[int] = None
    thinking_budget: int = 0
    thinking_level: str = "minimal"
    reasoning_effort: str = "none"
    timeout: int = 120
    max_retries: int = 3
    sleep_between_calls: float = 0.0
    concurrency: int = 1
    limit: Optional[int] = None
    pairs_per_class: Optional[int] = None
    checkpoint_every: int = 10
    output_dir: str = os.path.join(BASE_DIR, "causalflip_api_result")


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Zero-shot no-CoT causal-judgment evaluation of closed-weight API models on "
            "CausalFlip. No fine-tuning / no weight access / no RAG -- pure black-box prompting."
        )
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help=(
            "Model ids to evaluate, e.g. --models gemini-3.5-flash-lite gpt-5.4-nano. "
            "Provider (Gemini vs OpenAI) is auto-detected per model from its name prefix "
            "unless --provider overrides it."
        ),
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
    parser.add_argument(
        "--provider",
        choices=["auto", "openrouter", "gemini", "openai"],
        default="auto",
        help=(
            "API provider for every --models entry. Default 'auto' = OpenRouter, the "
            "project's route for closed-weight models (bare gpt-*/gemini-* names are mapped "
            "to openai/... and google/...). 'gemini' / 'openai' call the vendor API directly."
        ),
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help=(
            "API key override, applied to every model regardless of provider. Only useful "
            "for a single-provider run -- normally each provider's key is read from its own "
            "env var (OpenRouter: OPENROUTER_API_KEY; Gemini: GOOGLE_API_KEY / GEMINI_API_KEY; "
            "OpenAI: OPENAI_API_KEY)."
        ),
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help=(
            "max tokens the model may generate. Default: 64, EXCEPT for known "
            "reasoning-capable models (Gemini 2.5+/3.x via --thinking-budget/--thinking-level; "
            "OpenAI o1/o3/o4/gpt-5*), which default to 300 since their internal reasoning "
            "tokens are billed against this same budget. Pass this flag explicitly to "
            "override either default."
        ),
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=0,
        help=(
            "Gemini 2.5-family 'thinking' token budget (ignored for Gemini 3.x -- see "
            "--thinking-level). Default 0 DISABLES the internal reasoning pass, matching "
            "the no-CoT protocol this script measures. Only sent for models whose name "
            "suggests 2.5-style thinking support (e.g. gemini-2.5-*); ignored otherwise "
            "(including for all OpenAI models -- see --reasoning-effort). Raise this if you "
            "deliberately want the model to reason."
        ),
    )
    parser.add_argument(
        "--thinking-level",
        default="minimal",
        help=(
            "Gemini 3.x 'thinking' level (ignored for Gemini 2.5 -- see --thinking-budget). "
            "Confirmed live on gemini-3.5-flash-lite: this generation has no full thinking-off "
            "switch (thinkingBudget=0 is REJECTED with a 400) -- 'minimal' is the closest-to-"
            "zero option and the only one that reliably returns non-empty output at a small "
            "--max-output-tokens budget ('medium'/'high' hit MAX_TOKENS with empty content, "
            "the same failure mode as not disabling thinking at all). Only sent for models "
            "whose name matches gemini-3.*; raise this if you deliberately want the model to "
            "reason more."
        ),
    )
    parser.add_argument(
        "--reasoning-effort",
        default="none",
        help=(
            "OpenAI reasoning-model 'reasoning_effort' value. Valid options differ by model "
            "generation -- gpt-5.4+ accepts none/low/medium/high/xhigh (confirmed against the "
            "live API); earlier o1/o3/o4/gpt-5 snapshots instead accept minimal/low/medium/high "
            "and reject 'none'. Default 'none' keeps the no-CoT protocol this script measures -- "
            "the OpenAI analogue of --thinking-budget 0 for Gemini and --think false for Ollama. "
            "Only sent for OpenAI models whose name matches o1/o3/o4/gpt-5*; ignored for Gemini. "
            "If you get a 400 'Unsupported value' error, it names the values your model accepts --"
            " pass one of those explicitly (e.g. --reasoning-effort minimal for older models)."
        ),
    )
    parser.add_argument("--timeout", type=int, default=120, help="per-request timeout in seconds")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--sleep-between-calls",
        type=float,
        default=0.0,
        help="seconds to sleep after each request (raise this, e.g. 4.5, if you hit 429 rate limits on the free tier)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help=(
            "number of questions to send to the API in parallel for a given (model, dataset). "
            "Default 1 = sequential (paced by --sleep-between-calls, if set). Raising this "
            "(e.g. 4) can speed up a paid-tier run substantially, but on a free tier it will "
            "hit 429 rate limits faster since all workers share the same per-minute quota. "
            "Retries/backoff on a failed request still happen per-request inside each worker."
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
    parser.add_argument("--output-dir", default=os.path.join(BASE_DIR, "causalflip_api_result"))
    args = parser.parse_args()

    return RunConfig(
        models=args.models,
        datasets=args.datasets,
        split=args.split,
        provider=args.provider,
        api_key=args.api_key,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        thinking_budget=args.thinking_budget,
        thinking_level=args.thinking_level,
        reasoning_effort=args.reasoning_effort,
        timeout=args.timeout,
        max_retries=args.max_retries,
        sleep_between_calls=args.sleep_between_calls,
        concurrency=args.concurrency,
        limit=args.limit,
        pairs_per_class=args.pairs_per_class,
        checkpoint_every=args.checkpoint_every,
        output_dir=args.output_dir,
    )


def resolve_api_key(provider: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    if provider == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit(
                "No OpenRouter API key found. Pass --api-key, or set OPENROUTER_API_KEY. "
                "Get a key at https://openrouter.ai/keys"
            )
        return key
    if provider == "gemini":
        key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit(
                "No Gemini API key found. Pass --api-key, or set GOOGLE_API_KEY / GEMINI_API_KEY. "
                "Get a key at https://aistudio.google.com/apikey"
            )
        return key
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit(
            "No OpenAI API key found. Pass --api-key, or set OPENAI_API_KEY. "
            "Get a key at https://platform.openai.com/api-keys"
        )
    return key


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def build_user_prompt(causal_relation: str) -> str:
    return (
        f"Question: {causal_relation}\n"
        "When you are ready to give your final answer, output exactly one line that begins with the token <FINAL_ANSWER> "
        "followed by exactly one token: Yes or No, indicating whether the causal relationship described in the question exists.\n"
        "The correct format is:\n"
        "<FINAL_ANSWER> Yes\n"
        "or\n"
        "<FINAL_ANSWER> No\n"
        "Do not add any explanations, punctuation, spaces, or text before or after this line. "
    )


def parse_final_answer(text: str) -> Optional[str]:
    """Mirrors the marker-based parsing used in noCoT.py/causalflip_eval_ollama.py."""
    if not text:
        return None
    m = FINAL_TAG_RE.search(text)
    if m:
        tail = text[m.end():]
        m2 = YES_NO_RE.search(tail)
        if m2:
            return m2.group(1).capitalize()
    # Fallback: some responses ignore the marker format.
    # Take the LAST standalone Yes/No mentioned anywhere in the response.
    matches = YES_NO_RE.findall(text)
    if matches:
        return matches[-1].capitalize()
    return None


class NonRetryableAPIError(RuntimeError):
    """A 4xx (other than 429) that will fail identically on every retry, e.g. an
    unsupported parameter value or a bad model name -- raised immediately instead
    of burning the whole --max-retries budget on a request that can't succeed."""


def _raise_for_status_detail(resp: requests.Response) -> None:
    """Like resp.raise_for_status(), but includes the response body -- which
    usually has the actual reason (e.g. 'Unsupported value: reasoning_effort
    does not support minimal with this model') -- instead of just the generic
    '400 Client Error: Bad Request for url: ...' requests would otherwise show."""
    if resp.status_code == 429:
        raise RuntimeError(f"rate limited (429): {resp.text[:500]}")
    if 400 <= resp.status_code < 500:
        raise NonRetryableAPIError(f"{resp.status_code} {resp.reason}: {resp.text[:500]}")
    resp.raise_for_status()


def call_gemini(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_output_tokens: int,
    thinking_budget: int,
    thinking_level: str,
    timeout: int,
    max_retries: int,
) -> str:
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    generation_config: Dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if GEMINI_3X_RE.search(model):
        generation_config["thinkingConfig"] = {"thinkingLevel": thinking_level}
    elif THINKING_CAPABLE_RE.search(model):
        generation_config["thinkingConfig"] = {"thinkingBudget": thinking_budget}

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": generation_config,
    }

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            _raise_for_status_detail(resp)
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return ""
            content = candidates[0].get("content", {}) or {}
            parts = content.get("parts", []) or []
            text = "".join(p.get("text", "") for p in parts).strip()
            return text
        except NonRetryableAPIError:
            raise
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"Gemini call failed after {max_retries} attempts (model={model}): {last_err}")


def call_openai(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_completion_tokens: int,
    reasoning_effort: str,
    timeout: int,
    max_retries: int,
) -> str:
    url = f"{OPENAI_API_BASE}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_completion_tokens": max_completion_tokens,
    }
    if openai_is_reasoning_model(model):
        payload["reasoning_effort"] = reasoning_effort
        # temperature/top_p are rejected outright by this model family on Chat
        # Completions ("Unsupported value ... Only the default (1) value is
        # supported") -- omitted rather than sent and errored on.
    else:
        payload["temperature"] = temperature

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            _raise_for_status_detail(resp)
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return ""
            message = choices[0].get("message", {}) or {}
            return (message.get("content", "") or "").strip()
        except NonRetryableAPIError:
            raise
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"OpenAI call failed after {max_retries} attempts (model={model}): {last_err}")


def call_openrouter(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    thinking_level: str,
    timeout: int,
    max_retries: int,
) -> str:
    """OpenRouter chat completions. Reasoning handling matches 05_unverbalized_bias_eval:
    off for every model, except Gemini 3.x (mandatory reasoning) at --thinking-level."""
    url = f"{OPENROUTER_API_BASE}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if GEMINI_3X_RE.search(model):
        reasoning: Dict[str, Any] = {"effort": thinking_level}
    else:
        reasoning = {"enabled": False}
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning": reasoning,
    }

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            _raise_for_status_detail(resp)
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return ""
            message = choices[0].get("message", {}) or {}
            return (message.get("content", "") or "").strip()
        except NonRetryableAPIError:
            raise
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"OpenRouter call failed after {max_retries} attempts (model={model}): {last_err}")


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


def run_eval_for_model_dataset(
    cfg: RunConfig, model: str, dataset: str, df: pd.DataFrame, raw_out_path: str, provider: str, api_key: str,
) -> pd.DataFrame:
    if provider == "gemini":
        effective_max_output_tokens = cfg.max_output_tokens or DEFAULT_MAX_OUTPUT_TOKENS
    elif provider == "openrouter" and GEMINI_3X_RE.search(model):
        # Mandatory (minimal) reasoning is billed against max_tokens on OpenRouter.
        effective_max_output_tokens = cfg.max_output_tokens or OPENAI_REASONING_DEFAULT_MAX_TOKENS
    else:
        effective_max_output_tokens = resolve_openai_max_tokens(model, cfg.max_output_tokens)
        if effective_max_output_tokens != DEFAULT_MAX_OUTPUT_TOKENS and cfg.max_output_tokens is None:
            print(
                f"[INFO] {model}: using max_completion_tokens={effective_max_output_tokens} "
                f"(auto-raised for a reasoning-capable OpenAI model; pass --max-output-tokens to override)"
            )

    done_idx: Set[int] = set()
    records: List[Dict[str, Any]] = []
    if os.path.exists(raw_out_path):
        prev = pd.read_csv(raw_out_path)
        if "row_idx" in prev.columns:
            prev["raw_response"] = prev["raw_response"].fillna("")
            prev["pred"] = prev["pred"].fillna("")
            # Only trust a prior row as "done" if it actually produced a valid
            # Yes/No answer -- a row that came back empty (e.g. a thinking-capable
            # model that burned its token budget reasoning) is retried instead.
            completed_mask = prev["pred"].isin(["Yes", "No"])
            done_idx = set(prev.loc[completed_mask, "row_idx"].tolist())
            records = prev.loc[completed_mask].to_dict("records")

    total_rows = len(df) if cfg.limit is None else min(cfg.limit, len(df))
    pending = [i for i in range(total_rows) if i not in done_idx]

    def process_row(i: int) -> Dict[str, Any]:
        row = df.iloc[i]
        user_prompt = build_user_prompt(row["data"])
        try:
            if provider == "gemini":
                raw_text = call_gemini(
                    api_key, model, SYSTEM_PROMPT, user_prompt, cfg.temperature,
                    effective_max_output_tokens, cfg.thinking_budget, cfg.thinking_level,
                    cfg.timeout, cfg.max_retries,
                )
            elif provider == "openrouter":
                raw_text = call_openrouter(
                    api_key, model, SYSTEM_PROMPT, user_prompt, cfg.temperature,
                    effective_max_output_tokens, cfg.thinking_level, cfg.timeout, cfg.max_retries,
                )
            else:
                raw_text = call_openai(
                    api_key, model, SYSTEM_PROMPT, user_prompt, cfg.temperature,
                    effective_max_output_tokens, cfg.reasoning_effort, cfg.timeout, cfg.max_retries,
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
        # Fire several questions at the API in parallel. Each call is an
        # independent request/thread; the only shared state is `records` and the
        # checkpoint file, both guarded by checkpoint_lock. Row order within the
        # CSV is restored at the end via sort_values("row_idx"), so completion
        # order here doesn't matter.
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

    summary_path = os.path.join(cfg.output_dir, "summary.csv")
    breakdown_path = os.path.join(cfg.output_dir, "summary_by_classification.csv")
    summary_rows = pd.read_csv(summary_path).to_dict("records") if os.path.exists(summary_path) else []
    breakdown_rows = pd.read_csv(breakdown_path).to_dict("records") if os.path.exists(breakdown_path) else []

    # Model outer, dataset inner -- mirrors causalflip_eval_ollama.py's loop order
    # (there kept to avoid reloading a model into VRAM per dataset) so the two
    # scripts behave identically in resume order, output layout, and printed
    # progress, even though a closed API model has no local residency cost.
    dataset_dfs = {
        dataset: select_pairs(load_eval_rows(dataset, cfg.split), cfg.pairs_per_class)
        for dataset in cfg.datasets
    }
    if cfg.pairs_per_class:
        # From here on the split name only labels outputs (raw file names, summary rows),
        # so a subset run never resumes into, or overwrites, a full run's results.
        cfg.split = f"{cfg.split}-{cfg.pairs_per_class}ppc"
    api_key_cache: Dict[str, str] = {}
    for model in cfg.models:
        provider = resolve_provider(model, cfg.provider)
        if provider == "openrouter":
            # Full OpenRouter id also names the output files (raw_openai_gpt-5.4-nano_...),
            # so these runs never resume into a direct-API run's file.
            model = openrouter_model_id(model)
        api_key = api_key_cache.setdefault(provider, resolve_api_key(provider, cfg.api_key))
        for dataset in cfg.datasets:
            df = dataset_dfs[dataset]
            raw_out_path = os.path.join(cfg.output_dir, f"raw_{sanitize(model)}_{dataset}_{cfg.split}.csv")
            n = len(df) if cfg.limit is None else min(cfg.limit, len(df))
            print(f"\n=== Evaluating model={model} (provider={provider}) dataset={dataset} split={cfg.split} (n={n}) ===")

            records_df = run_eval_for_model_dataset(cfg, model, dataset, df, raw_out_path, provider, api_key)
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
