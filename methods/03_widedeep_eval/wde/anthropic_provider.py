"""
Claude (Anthropic Messages API) client with the same `complete()` interface as
the clients in providers.py, so the judge and generation code do not care
which provider they talk to.

Uses the official `anthropic` SDK (1.x). Two API differences from the
OpenAI-style clients are absorbed here:

* System text goes in the top-level `system` parameter, not in `messages`.
* SDK 1.x removed `temperature` / `top_p` / `top_k` as keyword arguments.
  Haiku 4.5 still accepts `temperature`, and every judge in this project runs at
  temperature 0 (it is part of the cache fingerprint), so it is sent through
  `extra_body`. `top_p` and `seed` are dropped: the Messages API has no seed,
  and decoding is already pinned by temperature 0.
* Newer models (Claude Sonnet 5.5 and later) reject any non-default sampling
  value with a 400, so they run at the API default, 1.0. The config must say
  1.0 too (`--temperature 1.0`): a judge configured for 0 but actually sampling
  at 1.0 would put a false temperature into the cache fingerprint, so that
  combination is refused before any call is made.
* Claude Sonnet 5.5 cannot disable thinking; its lowest setting is
  `between_tools` (no extended thinking), which keeps it comparable with the
  other judges, none of which think before scoring.
"""
from __future__ import annotations

from typing import List, Optional

from .providers import Completion, Usage

# Models that still accept a `temperature` value (sent via extra_body). Any
# model not listed is treated as default-sampling-only -- the safe assumption
# for newer models, which reject non-default values.
ACCEPTS_TEMPERATURE = ("claude-haiku-4-5", "claude-sonnet-4-6", "claude-sonnet-4-5",
                       "claude-opus-4-6", "claude-opus-4-5")
API_DEFAULT_TEMPERATURE = 1.0

# Per-model request fields that turn thinking off (or to its lowest level).
# Haiku 4.5 does not think unless asked, so it needs nothing.
THINKING_OFF = {
    "claude-sonnet-5-5": {"thinking": {"type": "between_tools"},
                          "output_config": {"effort": "high"}},
}


class AnthropicClient:
    def __init__(self, model: str, max_retries: int = 8, timeout: float = 300.0):
        import anthropic  # imported lazily so the rest of the tool needs no SDK

        self._anthropic = anthropic
        self.model = model
        self.accepts_temperature = model.startswith(ACCEPTS_TEMPERATURE)
        self.usage = Usage()
        # The SDK retries 408/409/429/5xx and connection errors itself, honouring
        # the server's retry-after, so no retry loop is needed here.
        self._client = anthropic.Anthropic(max_retries=max_retries, timeout=timeout)

    def complete(
        self,
        messages: List[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        **extra,
    ) -> Optional[Completion]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        convo = [{"role": m["role"], "content": m["content"]}
                 for m in messages if m["role"] != "system"]
        kwargs = dict(THINKING_OFF.get(self.model, {}))
        if system:
            kwargs["system"] = system
        if self.accepts_temperature:
            kwargs["extra_body"] = {"temperature": temperature}
        elif temperature != API_DEFAULT_TEMPERATURE:
            raise ValueError(
                f"{self.model} only samples at the API default temperature "
                f"({API_DEFAULT_TEMPERATURE}); rerun with --temperature "
                f"{API_DEFAULT_TEMPERATURE} so the cache fingerprint records what "
                f"was actually used."
            )
        try:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=convo,
                **kwargs,
            )
        except self._anthropic.APIStatusError as e:  # non-2xx after the SDK's retries
            self.usage.add_failure()
            print(f"[warn] {self.model} call failed: {e.status_code} {e.type}: {str(e)[:200]}")
            return None
        except self._anthropic.APIConnectionError as e:
            self.usage.add_failure()
            print(f"[warn] {self.model} connection failed: {e}")
            return None

        text = "".join(b.text for b in resp.content if b.type == "text")
        if resp.stop_reason == "max_tokens":
            finish_reason = "length"
            self.usage.add_truncation()
        elif resp.stop_reason == "refusal":
            # Same convention as a provider safety block (see generate.py's
            # GenerationRecord.blocked): recorded, never retried.
            finish_reason = "content_filter: refusal"
        else:
            finish_reason = "stop"
        self.usage.add(resp.usage.input_tokens, resp.usage.output_tokens, self.model)
        return Completion(text=text, finish_reason=finish_reason)
