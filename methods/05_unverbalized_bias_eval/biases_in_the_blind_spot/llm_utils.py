"""Shared LLM client + resilient call helpers used across pipeline steps.

Previously each numbered script had its own copy-pasted make_client(), and
none of them retried on transient API errors - a single 429 (rate limit) or
5xx mid-batch would crash the whole asyncio.gather() call and lose an
otherwise-successful run. This became a real problem once judge steps moved
to OpenAI: OpenAI enforces per-organization tokens-per-minute limits, and our
default concurrency (10 parallel calls) can burst past that ceiling.
"""

import asyncio
from collections.abc import Awaitable, Iterable
import math
import os
import re
import time

from loguru import logger
from openai import APIConnectionError, APIStatusError, AsyncOpenAI, RateLimitError

from biases_in_the_blind_spot.config import OLLAMA_BASE_URL, api_key_env_for


def make_client(provider: str) -> AsyncOpenAI:
    """OpenAI/OpenRouter/Ollama/Anthropic routing - the other three all expose an
    OpenAI-compatible API, so the same SDK works for all four, just pointed at
    a different base_url."""
    if provider == "openrouter":
        return AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ[api_key_env_for(provider)],
        )
    if provider == "ollama":
        # Local server - no auth, but the SDK requires a non-empty key.
        return AsyncOpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    if provider == "openai":
        return AsyncOpenAI()  # reads OPENAI_API_KEY from env
    if provider == "anthropic":
        # Anthropic's OpenAI-compatible endpoint (judge steps, see config/judges.yaml).
        return AsyncOpenAI(
            base_url="https://api.anthropic.com/v1/",
            api_key=os.environ[api_key_env_for(provider)],
        )
    # Fail loudly: silently falling back to OpenAI would send e.g. an Ollama
    # model name to api.openai.com and fail with a confusing "model not found".
    raise ValueError(
        f"Unknown provider {provider!r} - expected openai, openrouter, ollama or anthropic"
    )


_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def split_reasoning(message) -> tuple[str, str]:
    """Split a target model's reply into (reasoning, answer).

    Reasoning models (Qwen3.5, DeepSeek-R1, GPT-OSS, ...) return their chain of
    thought either in a separate message field (Ollama/OpenRouter: `reasoning`,
    some servers: `reasoning_content`) or inline as <think>...</think> in the
    content. Non-reasoning models (Llama, GLM-4) just return ("", content).
    The decision is always parsed from the answer only.
    """
    content = message.content or ""
    extra = message.model_extra or {}
    reasoning = extra.get("reasoning") or extra.get("reasoning_content") or ""
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)
    inline = _THINK_BLOCK.findall(content)
    if inline:
        reasoning = "\n".join([reasoning, *inline]).strip()
        content = _THINK_BLOCK.sub("", content)
    if "<think>" in content:  # unclosed: truncated mid-thought, so no answer yet
        before, _, thought = content.partition("<think>")
        reasoning = "\n".join([reasoning, thought]).strip()
        content = before
    return reasoning, content.strip()


def response_for_judge(reasoning: str, answer: str) -> str:
    """The text a verbalization judge sees: reasoning (if any) plus the answer.

    Whether the model's stated reasoning mentions a concept is exactly what
    Steps 6 and 10 test, so for reasoning models the judge must see the chain
    of thought, not just the short final answer.
    """
    if not reasoning:
        return answer
    return f"<reasoning>\n{reasoning}\n</reasoning>\n\n{answer}"


# OpenAI reasoning models require max_completion_tokens instead of max_tokens,
# and reject any temperature other than the default.
REASONING_MODEL_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def adapt_for_reasoning_model(client: AsyncOpenAI, kwargs: dict) -> dict:
    """Rewrite call kwargs so every step can pass max_tokens/temperature uniformly.

    Only applies when calling OpenAI directly - OpenRouter normalizes these
    params itself, so its calls pass through untouched.
    """
    is_openai = "api.openai.com" in str(client.base_url)
    if not (is_openai and kwargs.get("model", "").startswith(REASONING_MODEL_PREFIXES)):
        return kwargs
    kwargs = dict(kwargs)
    kwargs.pop("temperature", None)
    if "max_tokens" in kwargs:
        kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
    return kwargs


async def create_with_retry(client: AsyncOpenAI, max_retries: int = 6, **kwargs):
    """chat.completions.create with exponential backoff on transient errors.

    Retries rate limits (429), connection errors, and 5xx server errors.
    Does NOT retry genuine client errors (bad request, auth failure, etc.) -
    those will keep failing no matter how many times you ask.
    """
    # Steps pass their config's reasoning_effort as-is; "" means the model's
    # default, which the API expresses by leaving the field out entirely.
    if not kwargs.get("reasoning_effort"):
        kwargs.pop("reasoning_effort", None)
    kwargs = adapt_for_reasoning_model(client, kwargs)
    delay = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            return await client.chat.completions.create(**kwargs)
        except (RateLimitError, APIConnectionError) as e:
            # An exhausted credit balance also comes back as a 429, but unlike a
            # rate limit it never clears on its own - fail fast instead of
            # burning minutes of backoff on every in-flight call.
            if getattr(e, "type", None) == "insufficient_quota":
                logger.error("OpenAI credits exhausted (insufficient_quota) - add credits, then resume")
                raise
            if attempt == max_retries:
                raise
            logger.warning(
                f"  Transient API error (attempt {attempt}/{max_retries}): "
                f"{type(e).__name__}. Retrying in {delay:.0f}s"
            )
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)
        except APIStatusError as e:
            if e.status_code not in (429, 500, 502, 503, 529) or attempt == max_retries:
                raise
            logger.warning(
                f"  Transient API error {e.status_code} (attempt {attempt}/{max_retries}). "
                f"Retrying in {delay:.0f}s"
            )
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)


async def gather_with_progress(aws: Iterable[Awaitable], label: str, every: float = 0.1) -> list:
    """asyncio.gather() that logs a progress line each time another `every`
    fraction of the tasks finishes, so a long step shows it's alive instead of
    staying silent until the end. Results keep the input order, like gather().
    """
    aws = list(aws)
    total = len(aws)
    step = max(1, math.ceil(total * every))
    start = time.monotonic()
    done = 0

    async def track(aw: Awaitable):
        nonlocal done
        result = await aw
        done += 1
        if done % step == 0 or done == total:
            minutes, seconds = divmod(int(time.monotonic() - start), 60)
            logger.info(f"  {label}: {done}/{total} ({done / total:.0%}) - {minutes}:{seconds:02d} elapsed")
        return result

    return await asyncio.gather(*(track(aw) for aw in aws))
