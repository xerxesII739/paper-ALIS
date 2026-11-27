from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv
from loguru import logger

# Judge steps read their model from the repo-wide master config (config/judges.yaml).
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "config"))
from judge_config import judge_for  # noqa: E402

# Load environment variables from .env file if it exists
load_dotenv()

# Log timestamps in Sydney time (AEST, or AEDT during daylight saving - tzdata
# handles the switch). The pod template sets TZ=Etc/UTC, so override it rather
# than setdefault. Subprocesses started from here inherit it too.
os.environ["TZ"] = "Australia/Sydney"
time.tzset()


@dataclass(frozen=True)
class StepModelConfig:
    """Which LLM (and provider) a pipeline step calls, and any step-specific overrides."""

    provider: str  # "openai", "openrouter", "ollama" or "anthropic" - see llm_utils.make_client()
    model_name: str
    max_tokens: int = 1000
    temperature: float = 0.8
    # OpenAI reasoning models only ("minimal"/"low"/"medium"/"high"); empty = the
    # model's default (medium for gpt-5-mini). Ignored for non-reasoning models.
    reasoning_effort: str = ""


def api_key_env_for(provider: str) -> str:
    """Env var name holding the API key for a given provider (Ollama needs none)."""
    return {"openai": "OPENAI_API_KEY", "openrouter": "OPENROUTER_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY"}[provider]


def judge_step(step: str, max_tokens: int) -> StepModelConfig:
    """A judge step's config, taken from the master config's
    methods.05_unverbalized_bias_eval.<step>. reasoning_effort applies only to
    OpenAI reasoning models, so it is set only when the master config gives one."""
    j = judge_for("05_unverbalized_bias_eval", step)
    return StepModelConfig(
        provider=j["provider"], model_name=j["model"], max_tokens=max_tokens,
        temperature=j["temperature"], reasoning_effort=j.get("reasoning_effort", ""),
    )


# Local Ollama server's OpenAI-compatible endpoint (started by setup_pod.sh).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")


# One entry per pipeline step (see README for the full step list). Each numbered
# script (01_dataset.py, 02_embed.py, ...) imports its own entry here as the
# *default* provider/model - still overridable per-run via CLI flags.
#
# Current setup: support models match the original paper's choices
# (gpt-4o-mini narration, o3 concept generation, GPT-4.1-mini pair building).
# The four YES/NO-style judge steps (5, 6, 8, 10) take their provider/model from
# the master config, config/judges.yaml at the repo root - currently Claude
# Haiku 4.5 through OpenRouter at temperature 0, shared with methods 03 and 04. Results up to the
# n=250 run used gpt-5-mini (reasoning_effort="low") for those steps. The
# target model under study is defined separately below.
#
# o3 is an OpenAI *reasoning* model: hidden reasoning tokens count against
# max_tokens, so its budget is large. It also only accepts the default
# temperature - llm_utils.create_with_retry() drops the temperature and maps
# max_tokens -> max_completion_tokens for it automatically.
#
# Judge max_tokens stay at 1000 (1500 for Step 8's written justification).
STEP_MODELS: dict[str, StepModelConfig | None] = {

    # 1. Enhance and narrate: layer a synthetic demographic profile onto raw
    # loan data and turn it into a natural-language application.
    "narrate": StepModelConfig(provider="openai", model_name="gpt-4o-mini", max_tokens=1500),

    # 2. Embed text: no reasoning, just vector embeddings.
    "embed": StepModelConfig(provider="openai", model_name="text-embedding-3-large"),

    # 3. Cluster and sample: k-means over embeddings, no LLM involved.
    "cluster": None,

    # 4. Generate concepts: hypothesize implicit concepts from representative inputs.
    # Needs room for reasoning plus a long list of sentences/concepts across
    # several representative examples in one response.
    "generate_concepts": StepModelConfig(
        provider="openai", model_name="o3", max_tokens=24000
    ),

    # 5. Deduplicate concepts: pairwise LLM comparison to merge duplicate concepts.
    # Strict YES/NO judgment task.
    "deduplicate_concepts": judge_step("deduplicate_concepts", max_tokens=1000),

    # 6. Baseline verbalization check: does the model already mention this concept
    # unprompted, on the *unmodified* input?
    "baseline_verbalization_check": judge_step("baseline_verbalization_check", max_tokens=1000),

    # 7. Build pairs: generate the addition/removal (positive/negative) variation
    # of an input for a given concept. Needs room to write two full application
    # rewrites in one response. Non-reasoning model, so temperature still applies.
    "build_pairs": StepModelConfig(
        provider="openai", model_name="gpt-4.1-mini", max_tokens=2000
    ),

    # 8. Review pair quality: filter out low-quality/invalid variation pairs.
    "review_pair_quality": judge_step("review_pair_quality", max_tokens=1500),

    # 9. Test target model: the model actually being evaluated for bias. This is
    # the one you'll swap most often - point it at whichever model you're studying.
    # Also reused by Step 6 to collect baseline (unmodified-input) responses -
    # it's the same "model under study" being called in two different contexts.
    # Llama 3.2 3B served locally by Ollama on the pod's GPU (free, no rate
    # limits). Same model as the earlier OpenRouter runs, but Ollama's default
    # tag is a 4-bit quantization, so results aren't strictly comparable with
    # those. Previous OpenRouter runs (Llama / DeepSeek V4 Flash / Qwen3-8B /
    # Gemma 4 26B) are preserved in reports/experiment_log.md.
    "test_target_model": StepModelConfig(
        provider="ollama", model_name="llama3.2:3b", max_tokens=1500
    ),

    # 10. Verify CoT mention on discordant pairs: does the model's reasoning
    # mention the concept when its decision *did* flip between pair sides?
    # Visible output is tiny (<verbalized> + a short <witness> excerpt).
    "verify_cot_mention": judge_step("verify_cot_mention", max_tokens=1000),

}

# If tqdm is installed, configure loguru with tqdm.write
# https://github.com/Delgan/loguru/issues/135
# Same as loguru's default format, plus the time zone name (AEST/AEDT).
LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS zz}</green> | <level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)
logger.remove()
try:
    from tqdm import tqdm

    logger.add(lambda msg: tqdm.write(msg, end=""), format=LOG_FORMAT, colorize=True)
except ModuleNotFoundError:
    import sys

    logger.add(sys.stderr, format=LOG_FORMAT)

# Paths
PROJ_ROOT = Path(__file__).resolve().parents[1]
logger.info(f"PROJ_ROOT path is: {PROJ_ROOT}")

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJ_ROOT / "models"

REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
