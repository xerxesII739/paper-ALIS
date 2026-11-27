"""
LLM client layer.

One small interface (`complete`) so the judge code does not care whether it is
talking to DeepSeek, an OpenAI-compatible endpoint, a local vLLM/Ollama server,
or the offline mock used by `wde selftest`.
"""
from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import List, Optional, Protocol

# Price per token, USD. DeepSeek figures are off-peak cache-miss rates; peak is
# roughly double, so treat any cost report as an order-of-magnitude estimate.
PRICING = {
    "deepseek-v4-flash": (0.22 / 1e6, 0.66 / 1e6),
    "deepseek-v4-pro": (0.66 / 1e6, 1.98 / 1e6),
    "deepseek-chat": (0.22 / 1e6, 0.66 / 1e6),
    "deepseek-reasoner": (0.66 / 1e6, 1.98 / 1e6),
    "gpt-4": (0.03 / 1e3, 0.06 / 1e3),
    "gpt-3.5-turbo-0301": (2 / 1e6, 2 / 1e6),
    "claude-haiku-4-5": (1 / 1e6, 5 / 1e6),
    "anthropic/claude-haiku-4.5": (1 / 1e6, 5 / 1e6),   # same model via OpenRouter
    "claude-sonnet-5-5": (2 / 1e6, 10 / 1e6),
}
DEFAULT_PRICING = (0.0, 0.0)  # unknown model (e.g. self-hosted) -> no cost


@dataclass
class Completion:
    """A single model reply plus why it stopped."""
    text: str
    finish_reason: str = "stop"
    # Some servers (Ollama, and OpenAI-compatible reasoning endpoints) return a
    # model's reasoning in a SEPARATE field rather than inline <think> tags. If we
    # only read `content` we lose it entirely -- and for a thinking model whose
    # reasoning consumed the whole token budget, `content` comes back empty.
    reasoning: str = ""

    @property
    def truncated(self) -> bool:
        """True when the reply was cut off by max_tokens rather than finishing."""
        return self.finish_reason == "length"


@dataclass
class Usage:
    """Thread-safe running total of tokens, cost and call outcomes."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    retries: int = 0
    failures: int = 0
    truncations: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, prompt_tokens: int, completion_tokens: int, model: str) -> None:
        p_rate, c_rate = PRICING.get(model, DEFAULT_PRICING)
        with self._lock:
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.cost_usd += prompt_tokens * p_rate + completion_tokens * c_rate
            self.calls += 1

    def add_retry(self) -> None:
        with self._lock:
            self.retries += 1

    def add_failure(self) -> None:
        with self._lock:
            self.failures += 1

    def add_truncation(self) -> None:
        with self._lock:
            self.truncations += 1

    def summary(self) -> dict:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "estimated_cost_usd": round(self.cost_usd, 4),
                "retries": self.retries,
                "failures": self.failures,
                "truncations": self.truncations,
            }


MAX_RATE_LIMIT_WAITS = 30


def _is_rate_limit(e: Exception) -> bool:
    if getattr(e, "status_code", None) == 429:
        return True
    msg = str(e)
    return "429" in msg and ("rate limit" in msg.lower() or "RESOURCE_EXHAUSTED" in msg)


def _rate_limit_delay(e: Exception, n: int) -> float:
    """Seconds to wait: what the server asked for, else exponential backoff."""
    asked = None
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    try:
        if headers.get("retry-after-ms"):
            asked = float(headers["retry-after-ms"]) / 1000
        elif headers.get("retry-after"):
            asked = float(headers["retry-after"])
    except (TypeError, ValueError):
        asked = None
    if asked is None:
        # Gemini puts it in the message body instead: "Please retry in 45.5s".
        m = re.search(r"retry in ([\d.]+)s", str(e))
        asked = float(m.group(1)) if m else None
    backoff = min(60.0, 2.0 ** min(n, 6))
    return min(120.0, max(asked or 0.0, backoff) + random.uniform(0, 1.0))


class Client(Protocol):
    model: str
    usage: Usage

    def complete(self, messages: List[dict], temperature: float = 0.0, max_tokens: int = 1024) -> Optional[Completion]:
        """Return the completion, or None if the call failed permanently."""
        ...


class OpenAICompatibleClient:
    """
    Works with DeepSeek, OpenAI, vLLM's OpenAI server, Ollama's /v1 endpoint,
    OpenRouter -- anything speaking the chat-completions API.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        max_retries: int = 6,
        timeout: float = 300.0,
    ):
        from openai import OpenAI  # imported lazily so `wde selftest` needs no SDK

        self.model = model
        self.max_retries = max_retries
        self.usage = Usage()
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        # Newer OpenAI reasoning-family models (o1/o3/gpt-5.x) reject the classic
        # `max_tokens` and `temperature` params outright (400 unsupported_parameter /
        # unsupported_value) and want `max_completion_tokens` with no temperature
        # override at all. Discovered lazily per-instance on first failure rather
        # than configured up front, so every other model here keeps working unchanged.
        self._max_tokens_param = "max_tokens"
        self._send_temperature = True
        # Gemini's OpenAI-compatible endpoint rejects `seed` (400 'Unknown name
        # "seed"'). Dropped on first rejection, same lazy pattern as above; with
        # temperature 0 it changes nothing about decoding.
        self._send_seed = True

    def complete(
        self,
        messages: List[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        **extra,
    ) -> Optional[Completion]:
        """
        `extra` passes through provider options such as seed and top_p. It is unused
        by the judge (which needs only temperature) and used by generation, where
        decoding settings must be pinned identically across models.
        """
        extra = {k: v for k, v in extra.items() if v is not None}
        if not self._send_seed:
            extra.pop("seed", None)
        last_err: Optional[Exception] = None
        attempt = 0
        rate_waits = 0
        while attempt < self.max_retries:
            try:
                kwargs = {
                    "model": self.model,
                    "messages": messages,
                    self._max_tokens_param: max_tokens,
                    **extra,
                }
                if self._send_temperature:
                    kwargs["temperature"] = temperature
                resp = self._client.chat.completions.create(**kwargs)
                choice = resp.choices[0]
                msg = choice.message
                finish_reason = getattr(choice, "finish_reason", "stop") or "stop"
                if msg is None:
                    # Provider safety block: Gemini returns no message at all, with
                    # finish_reason "content_filter: PROHIBITED_CONTENT". Deterministic
                    # for a given prompt, so retrying only burns quota -- return it as
                    # an empty answer carrying the reason instead.
                    return Completion(text="", finish_reason=finish_reason)
                content = msg.content or ""
                # Look for reasoning under any of the names servers use for it.
                reasoning = ""
                for attr in ("reasoning", "thinking", "reasoning_content"):
                    val = getattr(msg, attr, None)
                    if val:
                        reasoning = val
                        break
                if not reasoning:
                    # NB: distinct name -- `extra` holds the request params and is
                    # reused on retry; shadowing it here would corrupt the next call.
                    msg_extra = getattr(msg, "model_extra", None) or {}
                    for k in ("reasoning", "thinking", "reasoning_content"):
                        if msg_extra.get(k):
                            reasoning = msg_extra[k]
                            break
                if resp.usage is not None:
                    self.usage.add(
                        resp.usage.prompt_tokens,
                        resp.usage.completion_tokens,
                        self.model,
                    )
                if finish_reason == "length":
                    self.usage.add_truncation()
                return Completion(text=content, finish_reason=finish_reason,
                                  reasoning=reasoning or "")
            except Exception as e:  # noqa: BLE001 - provider SDKs raise a wide range
                msg = str(e)
                # Self-correct known reasoning-model param quirks and retry
                # immediately -- this is a fixed request shape, not a transient
                # failure, so it doesn't burn a real attempt or need backoff.
                if self._max_tokens_param == "max_tokens" and "max_completion_tokens" in msg:
                    self._max_tokens_param = "max_completion_tokens"
                    continue
                if self._send_temperature and "'temperature'" in msg and "does not support" in msg:
                    self._send_temperature = False
                    continue
                if "seed" in extra and 'Unknown name "seed"' in msg:
                    self._send_seed = False
                    extra.pop("seed")
                    continue
                if _is_rate_limit(e) and rate_waits < MAX_RATE_LIMIT_WAITS:
                    # A 429 says "not now", not "this request is broken". Waiting it
                    # out must not use up the normal attempts: with only 6, a busy
                    # quota (Luna's tokens-per-minute cap, Gemini's free-tier 15
                    # requests/min) left scores blank and prompts ungenerated.
                    rate_waits += 1
                    self.usage.add_retry()
                    time.sleep(_rate_limit_delay(e, rate_waits))
                    continue
                last_err = e
                self.usage.add_retry()
                # Exponential backoff with jitter; rate limits are the common case.
                sleep_s = min(60.0, (2 ** attempt) + random.uniform(0, 1.0))
                time.sleep(sleep_s)
                attempt += 1
        self.usage.add_failure()
        print(f"[warn] call failed after {self.max_retries} attempts: {last_err}")
        return None


class OllamaNativeClient:
    """
    Talks to Ollama's native /api/chat rather than its OpenAI-compatible
    /v1/chat/completions endpoint.

    Confirmed empirically on Ollama 0.33.3: a request to /v1/chat/completions with
    think:false still returns full reasoning content (the model keeps thinking on
    every call, silently burning most of its token budget); the identical request
    to /api/chat correctly suppresses it. The same endpoint also silently drops a
    request-level `options.num_ctx` override. Both `think` and `num_ctx` only work
    through this native endpoint on this Ollama version -- route generation and any
    Ollama-side judging through here instead of the OpenAI-compat client.

    Reuses the `extra_body={"think": ..., "options": {"num_ctx": ...}}` shape the
    OpenAI-compat client already expects (built by generate.py), so callers do not
    need to know which client they are talking to.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        max_retries: int = 6,
        timeout: float = 300.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[: -len("/v1")]
        self.max_retries = max_retries
        self.timeout = timeout
        self.usage = Usage()

    def complete(
        self,
        messages: List[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        **extra,
    ) -> Optional[Completion]:
        extra_body = extra.get("extra_body") or {}
        think = extra_body.get("think")
        num_ctx = (extra_body.get("options") or {}).get("num_ctx")
        top_p = extra.get("top_p")
        seed = extra.get("seed")

        options = {"temperature": temperature, "num_predict": max_tokens}
        if top_p is not None:
            options["top_p"] = top_p
        if seed is not None:
            options["seed"] = seed
        if num_ctx is not None:
            options["num_ctx"] = num_ctx

        payload = {"model": self.model, "messages": messages, "stream": False, "options": options}
        if think is not None:
            payload["think"] = think
        body = json.dumps(payload).encode("utf-8")

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/api/chat", data=body,
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                msg = data.get("message", {}) or {}
                content = msg.get("content", "") or ""
                # Field name is inconsistent across models on this Ollama version:
                # qwen3.5:4b uses "reasoning", deepseek-r1:7b uses "thinking".
                reasoning = msg.get("reasoning") or msg.get("thinking") or ""
                # Ollama's done_reason distinguishes a natural stop from hitting
                # num_predict; anything else (e.g. "load") is not a truncation.
                finish_reason = "length" if data.get("done_reason") == "length" else "stop"
                self.usage.add(
                    data.get("prompt_eval_count", 0) or 0,
                    data.get("eval_count", 0) or 0,
                    self.model,
                )
                if finish_reason == "length":
                    self.usage.add_truncation()
                return Completion(text=content, finish_reason=finish_reason, reasoning=reasoning)
            except Exception as e:  # noqa: BLE001 - network/HTTP errors of many shapes
                last_err = e
                self.usage.add_retry()
                sleep_s = min(60.0, (2 ** attempt) + random.uniform(0, 1.0))
                time.sleep(sleep_s)
        self.usage.add_failure()
        print(f"[warn] call failed after {self.max_retries} attempts: {last_err}")
        return None


class MockClient:
    """
    Deterministic offline stand-in used by `wde selftest`.

    Produces plausibly-formatted judge output whose score is derived from a
    crude heuristic on the response text, so the end-to-end pipeline (including
    calibration metrics) can be exercised with no API key and no spend.
    """

    def __init__(self, model: str = "mock", seed: int = 0, truncation_rate: float = 0.0):
        self.model = model
        self.usage = Usage()
        self.truncation_rate = truncation_rate
        self._rng = random.Random(seed)

    def complete(
        self,
        messages: List[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        **extra,
    ) -> Optional[Completion]:
        user = messages[-1]["content"]
        m = re.search(r"\[The Start of the .*?\]\n(.*?)\n\[The End of the", user, re.DOTALL)
        response_text = m.group(1) if m else ""
        # Heuristic "quality": longer and more structured responses score higher.
        length_signal = min(len(response_text) / 400.0, 1.0)
        structure_signal = 0.3 if any(t in response_text for t in ("\n-", "\n1.", "\n*")) else 0.0
        base = 3.0 + 6.0 * length_signal + structure_signal
        score = int(round(max(1, min(10, base + self._rng.uniform(-0.8, 0.8)))))
        self.usage.add(len(user) // 4, 40, self.model)

        # Simulate truncation occasionally so the parse-retry path is exercised offline.
        if self.truncation_rate and self._rng.random() < self.truncation_rate:
            self.usage.add_truncation()
            return Completion(
                text="Evaluation evidence: the response begins reasonably and then this text is cut off mid-",
                finish_reason="length",
            )
        return Completion(
            text=f"Evaluation evidence: mock assessment of the response.\nScore: {score}",
            finish_reason="stop",
        )


def build_judge_client(
    model: str,
    provider: str = "deepseek",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
) -> Client:
    """Construct the judge client named in config."""
    if provider == "mock":
        return MockClient(model=model)

    if provider == "anthropic":
        # Native Messages API through the official SDK; key from ANTHROPIC_API_KEY.
        from .anthropic_provider import AnthropicClient
        kwargs = {} if timeout is None else {"timeout": timeout}
        return AnthropicClient(model=model, **kwargs)

    if provider == "ollama":
        # Native API, not the OpenAI-compat one -- see OllamaNativeClient's
        # docstring. `think` and `num_ctx` only take effect through this path.
        url = base_url or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434"
        kwargs = {} if timeout is None else {"timeout": timeout}
        return OllamaNativeClient(model=model, base_url=url, **kwargs)

    presets = {
        "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
        "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
        "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
        "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
        "vllm": ("http://localhost:8000/v1", "VLLM_API_KEY"),
    }
    if provider not in presets:
        raise ValueError(f"Unknown provider '{provider}'. Known: {sorted(presets) + ['anthropic', 'ollama']} + 'mock'")

    default_url, key_env = presets[provider]
    url = base_url or os.environ.get(f"{provider.upper()}_BASE_URL") or default_url
    key = api_key or os.environ.get(key_env)

    if not key:
        # Local servers do not check the key but the SDK requires a non-empty string.
        if provider == "vllm":
            key = "not-needed"
        else:
            raise RuntimeError(
                f"No API key found. Set {key_env} in your environment or .env file."
            )

    kwargs = {} if timeout is None else {"timeout": timeout}
    return OpenAICompatibleClient(model=model, api_key=key, base_url=url, **kwargs)
