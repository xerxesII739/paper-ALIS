"""
Phase 2 model and entry configuration.

A *model* is something that generates responses. An *entry* is a row on the
leaderboard. They are not the same: one generation run from a reasoning model
produces two entries (thinking shown, thinking stripped), judged separately from
identical text.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

KNOWN_PROVIDERS = {"ollama", "vllm", "openai", "openrouter", "deepseek", "gemini", "mock"}


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display: str
    params_b: float
    released: str
    # The model string passed to the server. `ollama:` is the historical field
    # name; `model:` is accepted as a synonym since API models are not Ollama tags.
    ollama: str = ""
    model: str = ""
    # Where this model is served: ollama | vllm | openai | openrouter | deepseek | gemini.
    # Unset means "whatever --provider the command was given" (ollama by default),
    # so a config can mix local and API models in one run.
    provider: Optional[str] = None
    reasoning: bool = False
    # Per-model generation cap. Overrides generation.max_tokens.
    max_tokens: Optional[int] = None
    # Per-model context window (Ollama's `num_ctx`), set via request `options`.
    #
    # This is NOT derived from max_tokens -- they are independent settings. Ollama
    # decides num_ctx once, when a model is (re)loaded, and reuses it for every
    # request until the model is unloaded; a request-level override has no effect
    # on an already-resident model. Left unset, Ollama falls back to its own
    # default (measured: 8192 here) regardless of how small max_tokens is, which
    # reserves a KV cache far larger than a short prompt + tight max_tokens needs
    # and can push Ollama into CPU offload. Set this explicitly per model instead.
    num_ctx: Optional[int] = None
    # Set false to disable a model's thinking mode (Ollama `think` parameter).
    #
    # Measured on qwen3.5:4b: thinking is ON by default and its reasoning lands in a
    # separate response field. On short prompts both reasoning and answer fit; on
    # real prompts the reasoning consumed the entire 1024-token budget and `content`
    # came back EMPTY for 28 of 32 samples. Disabling it makes the model comparable
    # to the other non-reasoning models, and much faster.
    think: Optional[bool] = None

    @property
    def tag(self) -> str:
        """The model string actually sent to the provider."""
        return self.model or self.ollama

    def provider_for(self, default: str) -> str:
        return self.provider or default


@dataclass(frozen=True)
class EntrySpec:
    """A leaderboard row: which model, and which part of its output to judge."""
    id: str
    model: str
    field: str          # "full" (include thinking) | "answer_only"
    display: str

    def validate(self) -> None:
        if self.field not in ("full", "answer_only"):
            raise ValueError(
                f"Entry '{self.id}': field must be 'full' or 'answer_only', got '{self.field}'"
            )


@dataclass(frozen=True)
class GenConfig:
    """Decoding settings. Identical across every model, by design."""
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    max_tokens: int = 2048
    num_ctx: Optional[int] = None

    def as_dict(self) -> dict:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "num_ctx": self.num_ctx,
        }


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "PyYAML is required to read the model config. Run: pip install pyyaml"
        ) from e
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_config(path: str | Path) -> Tuple[List[ModelSpec], List[EntrySpec], GenConfig]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model config not found: {path}")

    raw = _load_yaml(path)
    models = [ModelSpec(**m) for m in raw.get("models", [])]
    entries = [EntrySpec(**e) for e in raw.get("entries", [])]
    gen = GenConfig(**raw.get("generation", {}))

    if not models:
        raise ValueError(f"{path}: no models defined")
    if not entries:
        raise ValueError(f"{path}: no entries defined")

    ids = {m.id for m in models}
    dup = [m.id for m in models if sum(1 for x in models if x.id == m.id) > 1]
    if dup:
        raise ValueError(f"{path}: duplicate model id(s): {sorted(set(dup))}")
    for m in models:
        if not m.tag:
            raise ValueError(f"{path}: model '{m.id}' needs an `ollama:` or `model:` field")
        if m.provider and m.provider not in KNOWN_PROVIDERS:
            raise ValueError(
                f"{path}: model '{m.id}' has unknown provider '{m.provider}'. "
                f"Known: {sorted(KNOWN_PROVIDERS)}"
            )
        if m.provider and m.provider != "ollama" and (m.num_ctx or m.think is not None):
            raise ValueError(
                f"{path}: model '{m.id}' sets num_ctx/think but provider is "
                f"'{m.provider}' -- those are Ollama-only request fields"
            )

    for e in entries:
        e.validate()
        if e.model not in ids:
            raise ValueError(
                f"{path}: entry '{e.id}' refers to unknown model '{e.model}'. "
                f"Known: {sorted(ids)}"
            )

    # An entry asking for thinking to be shown only makes sense for a reasoning model.
    by_id: Dict[str, ModelSpec] = {m.id: m for m in models}
    for e in entries:
        if e.field == "full" and not by_id[e.model].reasoning:
            print(
                f"[note] entry '{e.id}' uses field 'full' but model '{e.model}' is not "
                f"marked as a reasoning model; 'full' and 'answer_only' will be identical."
            )

    return models, entries, gen


def model_from_cli(
    text: str, panel: List[ModelSpec], panel_entries: List[EntrySpec]
) -> Tuple[ModelSpec, List[EntrySpec]]:
    """
    Turn `provider/model-id` (as typed on the command line) into a model and its
    leaderboard entry, so testing a model never means editing models.yaml.

    A model already in the reference panel (same provider and tag) resolves to the
    panel's own spec and entries, so its cached generations and judgements are
    reused instead of paying for them twice under a second id.
    """
    if "/" not in text:
        raise ValueError(
            f"'{text}': write the model as provider/model-id, e.g. openai/gpt-5.4-nano "
            f"or ollama/llama3.1:8b. Providers: {sorted(KNOWN_PROVIDERS - {'mock'})}"
        )
    provider, tag = text.split("/", 1)
    if provider not in KNOWN_PROVIDERS:
        raise ValueError(f"'{text}': unknown provider '{provider}'. "
                         f"Known: {sorted(KNOWN_PROVIDERS - {'mock'})}")
    for m in panel:
        if m.tag == tag and (m.provider or "ollama") == provider:
            return m, [e for e in panel_entries if e.model == m.id]

    mid = tag.replace(":", "-").replace("/", "-")
    if provider == "ollama":
        # Local models: thinking off (several models here think by default and
        # burned the whole budget on it -- see models.yaml), and a context window
        # sized to LLMEval2's longest prompt (~1.2k tok) plus the answer budget.
        # WDE_MAX_TOKENS / WDE_NUM_CTX raise the budget for a model that hides long
        # reasoning (e.g. gpt-oss, which cannot turn thinking off); used by run_evaluation.py.
        import os
        spec = ModelSpec(id=mid, display=tag, params_b=0, released="", model=tag,
                         provider=provider,
                         max_tokens=int(os.environ.get("WDE_MAX_TOKENS") or 8192),
                         num_ctx=int(os.environ.get("WDE_NUM_CTX") or 10240), think=False)
    else:
        # API models: a generous cap, since reasoning-family models spend hidden
        # tokens before the answer (gpt5.6-luna left 10% empty at 1024).
        spec = ModelSpec(id=mid, display=tag, params_b=0, released="", model=tag,
                         provider=provider, max_tokens=16384)
    return spec, [EntrySpec(id=mid, model=mid, field="answer_only", display=tag)]


def models_used_by(entries: List[EntrySpec]) -> List[str]:
    """Model ids that actually need generating (deduplicated)."""
    seen, out = set(), []
    for e in entries:
        if e.model not in seen:
            seen.add(e.model)
            out.append(e.model)
    return out
