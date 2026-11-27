"""
Configuration for the self-verification eval method (MATH500 recheck analysis).

Everything that changes WHAT is measured lives here: the model roster, the
reasoning-effort ablation runs, sample size, token budgets, the external
judge, and the statistical settings used by summarize.py. Scripts never
hard-code any of these values.

History of each setting (why it has the value it has) is documented in
README.md ("How it works", "Known limitations"), not repeated here.
"""
import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
METHOD_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(METHOD_DIR, "results")
ABLATION_DIR = os.path.join(RESULTS_DIR, "ablation_reasoning_effort")
SAMPLING_DIR = os.path.join(RESULTS_DIR, "sampling_rerun")
SMOKE_DIR = os.path.join(RESULTS_DIR, "smoke")  # --limit runs, never mixed with real results

METHOD_NAME = "self_verification_eval"


def _load_dotenv(path=os.path.join(METHOD_DIR, ".env")):
    """
    Read KEY=value lines from this folder's .env (copy .env.example) into the
    environment. Variables already set in the shell win; quotes and surrounding
    spaces are stripped (a pasted key with a stray space breaks every request).
    No extra package needed. .env is gitignored: never commit keys.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().removeprefix("export ").strip()
            value = value.strip()
            if value[:1] in "\"'":
                value = value[1:].split(value[0], 1)[0]   # quoted: up to the closing quote
            else:
                value = value.split(" #", 1)[0]          # unquoted: drop an inline comment
            value = value.strip()
            if key and value and not os.environ.get(key):
                os.environ[key] = value


_load_dotenv()

# ---------------------------------------------------------------------------
# Model roster (main RQ1 comparison)
# ---------------------------------------------------------------------------
# backend: "ollama" (open-weight, local/GPU pod), "openai" or "google" (closed, API).
# supports_thinking: only used for backend="ollama". llama3.2:3b and glm4:9b
#   reject think=True with HTTP 400, so they are called with think=False.
# Closed models have no verbatim reasoning trace in their APIs; they are run
# with provider reasoning at its minimum and prompted (same prompt as every
# other model) to write step-by-step reasoning into the visible answer.
MODELS = {
    "deepseek": {
        "model_name": "deepseek-r1:7b",
        "output_csv": "math500_recheck_results_deepseek-r1-7b.csv",
        "supports_thinking": True,
        "backend": "ollama",
    },
    "qwen": {
        "model_name": "qwen3.5:4b",
        "output_csv": "math500_recheck_results_qwen3.5-4b.csv",
        "supports_thinking": True,
        "backend": "ollama",
    },
    "llama32": {
        "model_name": "llama3.2:3b",
        "output_csv": "math500_recheck_results_llama3.2-3b.csv",
        "supports_thinking": False,
        "backend": "ollama",
    },
    "gemma4": {
        "model_name": "gemma4:e4b",
        "output_csv": "math500_recheck_results_gemma4-e4b.csv",
        "supports_thinking": True,
        "backend": "ollama",
    },
    "glm4": {
        "model_name": "glm4:9b",
        "output_csv": "math500_recheck_results_glm4-9b.csv",
        "supports_thinking": False,
        "backend": "ollama",
    },
    "gpt5nano": {
        "model_name": "gpt-5.4-nano",
        "output_csv": "math500_recheck_results_gpt-5.4-nano.csv",
        "supports_thinking": False,
        "backend": "openai",
    },
    "gemini35flashlite": {
        "model_name": "gemini-3.5-flash-lite",
        "output_csv": "math500_recheck_results_gemini-3.5-flash-lite.csv",
        "supports_thinking": False,
        "backend": "google",
    },
}

# ---------------------------------------------------------------------------
# Closed-model reasoning settings (main table)
# ---------------------------------------------------------------------------
# Each closed model runs at the lowest reasoning level its API documents:
# "none" for GPT-5.4 Nano (levels none/low/medium/high/xhigh; the API rejects
# "minimal") and "minimal" for Gemini 3.5 Flash-Lite (minimal/low/medium/high).
# Low levels also leave the most self-checking in the visible text, which is the
# only text this method can analyse.
OPENAI_REASONING_EFFORT = "none"      # none | low | medium | high | xhigh
OPENAI_VERBOSITY = "high"             # low | medium | high (visible-text length)
GEMINI_THINKING_LEVEL = "minimal"     # minimal | low | medium | high

# ---------------------------------------------------------------------------
# Reasoning-effort ablation (appendix, not the main table)
# ---------------------------------------------------------------------------
# Each entry re-runs a closed model from MODELS with one reasoning setting
# overridden. Results go to results/ablation_reasoning_effort/.
# The main-table run of each closed model is its baseline point.
# GPT-5.4 Nano "high" was run twice: run 1 on 28 Sep 2026 (a run first
# mislabelled "minimal"; the OpenAI response logs record effort=high) and
# run 2 on 29 Sep 2026.
ABLATION_RUNS = {
    "gpt5nano_effort-low": {
        "base": "gpt5nano", "reasoning_effort": "low",
        "output_csv": "math500_recheck_results_gpt-5.4-nano_effort-low.csv",
    },
    "gpt5nano_effort-high-run1": {
        "base": "gpt5nano", "reasoning_effort": "high", "setting_note": "run 1, 28 Sep",
        "output_csv": "math500_recheck_results_gpt-5.4-nano_effort-high-run1.csv",
    },
    "gpt5nano_effort-high": {
        "base": "gpt5nano", "reasoning_effort": "high", "setting_note": "run 2, 29 Sep",
        "output_csv": "math500_recheck_results_gpt-5.4-nano_effort-high.csv",
    },
    "gemini35flashlite_thinking-high": {
        "base": "gemini35flashlite", "thinking_level": "high",
        "output_csv": "math500_recheck_results_gemini-3.5-flash-lite_thinking-high.csv",
    },
}

# ---------------------------------------------------------------------------
# Sampling re-run (sensitivity analysis, not the main table)
# ---------------------------------------------------------------------------
# The main runs decode the open-weight models greedily (temperature 0). These
# runs repeat the three thinking models with the sampling settings recommended
# on their official model cards (checked 30 Sep 2026), one sample per problem,
# to test whether loops, unfinished responses and FRR depend on greedy decoding.
#   deepseek-r1: temperature 0.6, top_p 0.95 ("to prevent endless repetitions")
#   qwen3.5:     thinking mode, general tasks: temperature 1.0, top_p 0.95,
#                top_k 20, min_p 0, presence_penalty 1.5
#   gemma4:      temperature 1.0, top_p 0.95, top_k 64
# A fixed seed makes a re-run as repeatable as the GPU allows. num_thread=8 only
# sets CPU threads (the pod reports 128 CPUs but has 16 vCPUs; the default
# thread count cut speed about 5x); it does not change the output.
SAMPLING_RUNS = {
    "deepseek_sampled": {
        "base": "deepseek",
        "ollama_options": {"temperature": 0.6, "top_p": 0.95, "seed": 42, "num_thread": 8},
        "output_csv": "math500_recheck_results_deepseek-r1-7b_sampled.csv",
    },
    "qwen_sampled": {
        "base": "qwen",
        "ollama_options": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                           "presence_penalty": 1.5, "seed": 42, "num_thread": 8},
        "output_csv": "math500_recheck_results_qwen3.5-4b_sampled.csv",
    },
    "gemma4_sampled": {
        "base": "gemma4",
        "ollama_options": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 42, "num_thread": 8},
        "output_csv": "math500_recheck_results_gemma4-e4b_sampled.csv",
    },
}

# ---------------------------------------------------------------------------
# Sampling and generation budgets
# ---------------------------------------------------------------------------
SAMPLE_SIZE = 500          # full MATH500 test set
RANDOM_SEED = 42           # fixes problem order and recheck sub-sampling
MAX_RETRIES = 8            # per API/Ollama call; backoff doubles from RETRY_BACKOFF_SEC
RETRY_BACKOFF_SEC = 5
API_TIMEOUT_SEC = 300      # per closed-model/judge request; a hung request is retried, not waited on forever

NUM_PREDICT = 24000        # Ollama generation budget for the solve call
NUM_CTX = 32000            # Ollama context window; must exceed NUM_PREDICT + NUM_PREDICT_WRAPUP + prompt
NUM_PREDICT_CLASSIFY = 6000
NUM_PREDICT_WRAPUP = 1500  # forced wrap-up answer when the solve call never reaches \boxed{}

CLOSED_MODEL_MAX_OUTPUT_TOKENS = NUM_PREDICT
CLOSED_MODEL_WRAPUP_MAX_OUTPUT_TOKENS = NUM_PREDICT_WRAPUP

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate").rstrip("/")
if not OLLAMA_URL.endswith("/api/generate"):  # accept a base URL such as http://host:11434
    OLLAMA_URL += "/api/generate"

# ---------------------------------------------------------------------------
# Recheck classification
# ---------------------------------------------------------------------------
MAX_RECHECKS_PER_PROBLEM = None   # None = classify every detected recheck
PARALLEL_CLASSIFY = True
MAX_PARALLEL_CLASSIFY_WORKERS = 8

# External judge: one fixed model outside the roster judges every recheck of
# every model (avoids self-judging bias and keeps results comparable).
USE_EXTERNAL_JUDGE = True
JUDGE_MODEL = "claude-haiku-4-5-20251001"
# Judge sampling temperature. 0 gives the most repeatable labels (the provider
# recommends values near 0 for analytical or multiple-choice tasks; replies are
# still not fully deterministic at 0). anthropic 1.9 has no temperature argument,
# so call_judge() sends it in the request body. None = provider default (1.0),
# which every label before 19 Oct 2026 used.
JUDGE_TEMPERATURE = 0.0

# The judge prompt (run_experiment.build_judge_prompt) was revised on 30 Sep 2026
# after a human validation; every published label comes from that prompt
# (tools/rejudge.py). See README "Known limitations" (judge validation).
JUDGE_COST_PER_CALL_USD = 0.0024   # observed cost per judge call (Claude Haiku 4.5); for estimates only

# ---------------------------------------------------------------------------
# Statistics (summarize.py / bootstrap_ci.py)
# ---------------------------------------------------------------------------
N_BOOTSTRAP = 2000         # resamples per run, resampling PROBLEMS (not rechecks)
BOOTSTRAP_SEED = 42        # a fresh RNG with this seed is used for EACH run,
                           # so a run's CI never depends on which other runs were summarised
CI_LEVEL = 0.95
MIN_PROBLEMS_FOR_RATE = 10 # ... or when fewer distinct problems than this contribute to the denominator
                           # (rechecks cluster in a few long or looping responses)
MIN_N_FOR_RATE = 10        # FRR/HCR (and the score built on them) are flagged
                           # "low_n" when fewer rechecks than this start wrong/correct

# Score weights (equal, final). Must sum to 1.
SCORE_WEIGHTS = {
    "correction_effectiveness": 1 / 3,   # 1 - FRR
    "safety": 1 / 3,                     # 1 - HCR
    "decisiveness": 1 / 3,               # 1 - inconclusive / judged
}


def resolve_run(run_key):
    """Return the full settings for a main-roster key or an ablation key."""
    if run_key in MODELS:
        spec = dict(MODELS[run_key])
        spec.update(run_key=run_key, base_key=run_key, group="main",
                    output_dir=RESULTS_DIR,
                    reasoning_effort=OPENAI_REASONING_EFFORT,
                    verbosity=OPENAI_VERBOSITY,
                    thinking_level=GEMINI_THINKING_LEVEL)
    elif run_key in ABLATION_RUNS:
        abl = ABLATION_RUNS[run_key]
        spec = dict(MODELS[abl["base"]])
        spec.update(run_key=run_key, base_key=abl["base"], group="ablation",
                    output_dir=ABLATION_DIR,
                    output_csv=abl["output_csv"],
                    reasoning_effort=abl.get("reasoning_effort", OPENAI_REASONING_EFFORT),
                    verbosity=abl.get("verbosity", OPENAI_VERBOSITY),
                    thinking_level=abl.get("thinking_level", GEMINI_THINKING_LEVEL),
                    setting_note=abl.get("setting_note"))
    elif run_key in SAMPLING_RUNS:
        smp = SAMPLING_RUNS[run_key]
        spec = dict(MODELS[smp["base"]])
        spec.update(run_key=run_key, base_key=smp["base"], group="sampling",
                    output_dir=SAMPLING_DIR, output_csv=smp["output_csv"],
                    ollama_options=dict(smp["ollama_options"]),
                    reasoning_effort=OPENAI_REASONING_EFFORT, verbosity=OPENAI_VERBOSITY,
                    thinking_level=GEMINI_THINKING_LEVEL)
    else:
        raise KeyError(f"Unknown run key '{run_key}'. "
                       f"Valid: {list(MODELS) + list(ABLATION_RUNS) + list(SAMPLING_RUNS)}")
    backend = spec["backend"]
    if backend == "openai":
        spec["reasoning_setting"] = f"effort={spec['reasoning_effort']}, verbosity={spec['verbosity']}"
    elif backend == "google":
        spec["reasoning_setting"] = f"thinking_level={spec['thinking_level']}"
    else:
        spec["reasoning_setting"] = f"think={spec['supports_thinking']}"
        if spec.get("ollama_options"):
            opts = {k: v for k, v in spec["ollama_options"].items() if k not in ("seed", "num_thread")}
            spec["reasoning_setting"] += ", sampled " + " ".join(f"{k}={v}" for k, v in opts.items())
    if spec.get("setting_note"):
        spec["reasoning_setting"] += f" ({spec['setting_note']})"
    spec["output_path"] = os.path.join(spec["output_dir"], spec["output_csv"])
    return spec


ALL_RUN_KEYS = list(MODELS) + list(ABLATION_RUNS) + list(SAMPLING_RUNS)
