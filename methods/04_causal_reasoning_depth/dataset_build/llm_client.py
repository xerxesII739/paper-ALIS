"""
Provider-agnostic LLM call helper for the dataset-build pipeline
(causal filtering + Q&A generation). This LLM is the "generator/classifier"
used to BUILD the benchmark -- it is NOT one of the models under evaluation.

Picks a provider based on whichever API key is set in the environment:
  - ANTHROPIC_API_KEY -> Anthropic Messages API
  - GOOGLE_API_KEY    -> Gemini generateContent API
  - OPENAI_API_KEY    -> OpenAI Chat Completions API
Uses plain `requests` calls (no SDK) to avoid dependency/version conflicts
with whatever is already pinned in requirements.txt.

IMPORTANT: pick a generator model that is NOT in your evaluation roster
(e.g. not GPT-5.4 Nano or Gemini 3.5 Flash-Lite). Using an evaluated model
(or a close sibling) to also write the questions biases results in that
model's favour, since it phrases the causal claim in language matching its
own reasoning patterns. Defaults below are chosen to sit outside the roster.
"""
import json
import os
import time

import requests
from requests.adapters import HTTPAdapter

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Reuse one persistent connection (keep-alive) across all calls instead of
# opening a fresh TCP+TLS connection per request. On some Windows setups a
# misconfigured IPv6 path adds a ~20-40s fallback delay to EVERY new
# connection; pooling avoids paying that tax on every single call.
_session = requests.Session()
_session.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=4))

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_URL_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# No fixed URL for Ollama -- it's whatever host is currently serving it (a
# RunPod pod's proxy URL, a local machine, etc.), so it's read from env/arg
# instead of hardcoded like the three cloud APIs above.

# Kept deliberately OUTSIDE the eval roster (not GPT-5.4 Nano / Gemini 3.5 Flash-Lite).
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_GOOGLE_MODEL = "gemini-3.6-flash"
DEFAULT_OPENAI_MODEL = "gpt-5-mini"


class LLMError(RuntimeError):
    pass


def _provider():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("GOOGLE_API_KEY"):
        return "google"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    raise LLMError(
        "No API key found. Set ANTHROPIC_API_KEY, GOOGLE_API_KEY, or OPENAI_API_KEY in "
        "your environment (e.g. in a .env file loaded via python-dotenv) before running this script."
    )


REQUIRED_KEY = {"anthropic": "ANTHROPIC_API_KEY", "google": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY",
                "openrouter": "OPENROUTER_API_KEY"}


def call_llm(prompt: str, system: str = None, max_tokens: int = 1024,
             temperature: float = 0.0, retries: int = 3,
             provider: str = None, model: str = None,
             ollama_url: str = None) -> str:
    """Send a single prompt, return the raw text response.

    By default, auto-picks whichever provider has an API key set (existing
    single-model behaviour). Pass `provider` ("anthropic"/"google"/"openai"/
    "ollama") and optionally `model` to call a SPECIFIC model regardless of
    which key was set first -- needed for the filter ensemble, which calls
    all 3 cloud providers on every article, not just one auto-picked
    provider.

    `provider="ollama"` is for OPEN-WEIGHT models served by Ollama (locally,
    or remotely e.g. a RunPod pod) -- no API key needed, just a reachable
    URL. Pass it as `ollama_url`, or set OLLAMA_BASE_URL in the environment.

    `provider="openrouter"` is for CLOSED-WEIGHT models under evaluation
    (project convention for methods 02-05, same as 05_unverbalized_bias_eval);
    `model` is the OpenRouter id, e.g. "openai/gpt-5.4-nano".
    """
    if provider is None:
        provider = _provider()
    elif provider == "ollama":
        if not (ollama_url or os.environ.get("OLLAMA_BASE_URL")):
            raise LLMError("provider='ollama' needs ollama_url= or OLLAMA_BASE_URL set "
                            "(e.g. your RunPod pod's proxy URL, like "
                            "https://<pod-id>-11434.proxy.runpod.net)")
    elif not os.environ.get(REQUIRED_KEY[provider]):
        raise LLMError(f"{REQUIRED_KEY[provider]} is not set, but provider={provider!r} was requested.")

    last_err = None
    for attempt in range(retries):
        try:
            if provider == "anthropic":
                return _call_anthropic(prompt, system, max_tokens, temperature, model)
            if provider == "google":
                return _call_gemini(prompt, system, max_tokens, temperature, model)
            if provider == "ollama":
                return _call_ollama(prompt, system, max_tokens, temperature, model, ollama_url)
            if provider == "openrouter":
                return _call_openrouter(prompt, system, max_tokens, temperature, model)
            return _call_openai(prompt, system, max_tokens, temperature, model)
        except (requests.RequestException, LLMError) as e:
            last_err = e
            wait = 2 ** attempt
            time.sleep(wait)
    raise LLMError(f"LLM call failed after {retries} retries: {last_err}")


def _call_anthropic(prompt, system, max_tokens, temperature, model=None):
    # Some newer Anthropic models reject `temperature` entirely ("deprecated
    # for this model"). Anthropic's error body has no structured `param`
    # field like OpenAI's (just a free-text `message`), so detect it by
    # substring match and drop the param, then retry once.
    model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
    headers = {
        "x-api-key": os.environ["ANTHROPIC_API_KEY"],
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        payload["system"] = system

    for _ in range(2):
        resp = _session.post(ANTHROPIC_URL, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            data = resp.json()
            return "".join(block.get("text", "") for block in data.get("content", []))
        if resp.status_code == 400:
            try:
                message = resp.json().get("error", {}).get("message", "")
            except ValueError:
                message = ""
            if "temperature" in message.lower() and "temperature" in payload:
                payload.pop("temperature")
                continue
        raise LLMError(f"Anthropic API error {resp.status_code}: {resp.text[:500]}")
    raise LLMError("Anthropic call failed after temperature-drop retry.")


def _call_gemini(prompt, system, max_tokens, temperature, model=None):
    # Newer Gemini models spend part of the token budget on invisible "thinking"
    # tokens before the visible answer -- with a small budget that can consume
    # the whole thing and leave empty output (finishReason=MAX_TOKENS). This
    # model rejected the thinkingConfig/thinkingBudget=0 override (400 invalid
    # argument), so instead of guessing at an unfamiliar schema, just retry
    # once with a much bigger budget so thinking tokens can't starve the
    # visible answer.
    model = model or os.environ.get("GOOGLE_MODEL", DEFAULT_GOOGLE_MODEL)
    url = GEMINI_URL_TMPL.format(model=model)
    headers = {"content-type": "application/json"}
    params = {"key": os.environ["GOOGLE_API_KEY"]}
    generation_config = {"maxOutputTokens": max_tokens, "temperature": temperature}
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": generation_config,
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}

    bumped = False
    for _ in range(2):
        resp = _session.post(url, headers=headers, params=params, json=payload, timeout=60)
        if resp.status_code != 200:
            raise LLMError(f"Gemini API error {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise LLMError(f"Gemini returned no candidates: {json.dumps(data)[:500]}")
        candidate = candidates[0]
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        # MAX_TOKENS means the response was CUT OFF -- even if `text` is
        # non-empty, it's a truncated/incomplete answer (e.g. JSON chopped
        # mid-object), not a usable one. Don't just check for empty text.
        if candidate.get("finishReason") == "MAX_TOKENS" and not bumped:
            generation_config["maxOutputTokens"] = max(max_tokens * 8, 2048)
            bumped = True
            continue
        if candidate.get("finishReason") == "MAX_TOKENS":
            raise LLMError("Gemini response still truncated (finishReason=MAX_TOKENS) even "
                            "at a bumped token budget - raise max_tokens further in the caller.")
        return text
    raise LLMError("Gemini call failed after budget-bump retry.")


def _call_openai(prompt, system, max_tokens, temperature, model=None):
    # Newer "reasoning" models (gpt-5-*, o1, o3, ...) reject `max_tokens` (want
    # `max_completion_tokens` instead) and sometimes reject non-default
    # `temperature`. Rather than hardcode a model list, adapt to whatever the
    # API's 400 response says is unsupported and retry once.
    model = model or os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
    headers = {
        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
        "content-type": "application/json",
    }
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": messages,
    }
    resp = None
    for _ in range(4):
        resp = _session.post(OPENAI_URL, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            finish_reason = data["choices"][0].get("finish_reason")
            if not content and finish_reason == "length":
                # Reasoning tokens consumed the whole budget before any visible
                # output. Cut reasoning effort and double the budget, then retry.
                if payload.get("reasoning_effort") != "minimal":
                    payload["reasoning_effort"] = "minimal"
                    budget_key = "max_completion_tokens" if "max_completion_tokens" in payload else "max_tokens"
                    payload[budget_key] = max(payload[budget_key], 1024)
                    continue
                raise LLMError("OpenAI returned empty content even at minimal reasoning effort "
                                "(finish_reason=length) - raise max_tokens in the caller.")
            return content
        if resp.status_code == 400:
            try:
                err = resp.json().get("error", {})
            except ValueError:
                err = {}
            param, code = err.get("param"), err.get("code")
            if code == "unsupported_parameter" and param == "max_tokens" and "max_tokens" in payload:
                payload["max_completion_tokens"] = payload.pop("max_tokens")
                continue
            if param == "temperature" and "temperature" in payload:
                payload.pop("temperature")
                continue
            if param == "reasoning_effort" and "reasoning_effort" in payload:
                payload.pop("reasoning_effort")
                continue
        break
    raise LLMError(f"OpenAI API error {resp.status_code}: {resp.text[:500]}")


def _call_openrouter(prompt, system, max_tokens, temperature, model):
    # Reasoning is left at the model's default, as in the earlier direct
    # OpenAI/Gemini runs. OPENROUTER_REASONING overrides it, the counterpart of
    # OLLAMA_THINK for Vanilla runs: "off" sends reasoning.enabled=false; any
    # other value is sent as reasoning.effort (Gemini 3.x rejects "off" --
    # use "minimal" there, as 05_unverbalized_bias_eval does).
    if not model:
        raise LLMError("provider='openrouter' requires an explicit model= (OpenRouter id, "
                        "e.g. 'openai/gpt-5.4-nano').")
    headers = {
        "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
        "content-type": "application/json",
    }
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": messages,
    }
    reasoning = os.environ.get("OPENROUTER_REASONING", "").strip().lower()
    if reasoning in ("off", "false", "0", "no"):
        payload["reasoning"] = {"enabled": False}
    elif reasoning:
        payload["reasoning"] = {"effort": reasoning}

    for bumped in (False, True):
        resp = _session.post(OPENROUTER_URL, headers=headers, json=payload, timeout=120)
        if resp.status_code != 200:
            raise LLMError(f"OpenRouter API error {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        if "choices" not in data:
            raise LLMError(f"OpenRouter returned no choices: {json.dumps(data)[:500]}")
        choice = data["choices"][0]
        content = (choice.get("message") or {}).get("content") or ""
        if not content and choice.get("finish_reason") == "length" and not bumped:
            # Hidden reasoning used the whole budget before any visible output --
            # same failure mode handled in _call_openai/_call_gemini.
            payload["max_tokens"] = max(max_tokens * 8, 2048)
            continue
        return content
    raise LLMError("OpenRouter returned empty content even at a bumped token budget "
                    "(finish_reason=length) - raise max_tokens in the caller.")


def _call_ollama(prompt, system, max_tokens, temperature, model, ollama_url=None):
    # No fixed hostname -- Ollama's URL depends on wherever it's currently
    # running (a RunPod pod, localhost, ...). Longer timeout than the cloud
    # APIs: a cold model (not yet loaded into GPU memory) can take a while
    # on the first call after the pod starts or after switching models.
    base_url = (ollama_url or os.environ.get("OLLAMA_BASE_URL", "")).rstrip("/")
    if not base_url:
        raise LLMError("No Ollama URL configured (ollama_url= or OLLAMA_BASE_URL).")
    if not model:
        raise LLMError("provider='ollama' requires an explicit model= (Ollama's local tag, "
                        "e.g. 'llama3.2:3b').")

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    # Optional: OLLAMA_THINK=false turns off hidden "thinking" for models that
    # have it (Qwen3.5, deepseek-r1, ...) -- used for Vanilla ("do not
    # explain") runs, where silent thinking would otherwise eat the token
    # budget and return an empty answer. Unset = Ollama's default.
    think = os.environ.get("OLLAMA_THINK", "").strip().lower()
    if think in ("false", "0", "no"):
        payload["think"] = False
    resp = _session.post(f"{base_url}/api/chat", json=payload, timeout=300)
    if resp.status_code != 200:
        raise LLMError(f"Ollama API error {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    return data.get("message", {}).get("content", "")


def call_llm_json(prompt: str, system: str = None, max_tokens: int = 1024,
                   temperature: float = 0.0, retries: int = 3,
                   provider: str = None, model: str = None) -> dict:
    """Call the LLM and parse a JSON object out of the response.

    Strips markdown code fences if present and raises LLMError if the
    response is not valid JSON after cleanup. See call_llm() for provider/model.
    """
    raw = call_llm(prompt, system=system, max_tokens=max_tokens,
                    temperature=temperature, retries=retries,
                    provider=provider, model=model)
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
        raise LLMError(f"Could not parse JSON from LLM response: {e}\nRaw: {raw[:500]}")
