"""
Pointwise WideDeep judge.

Keeps WideDeep's two structural ideas:
  * WIDE  -- several aspect "neurons" assess the same response independently.
  * DEEP  -- in later layers each neuron re-assesses after seeing its own prior
             verdict and its neighbours' verdicts (the "panel discussion").

Drops the pairwise scaffolding: there is one response, so there are no answer
positions to swap. Position bias is replaced by leniency/compression as the
failure mode to watch, which is what the rubric anchors in aspects.py target.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .aspects import Aspect
from .prompts import PROMPT_VERSION, build_layer1_messages, build_layer2_messages
from .providers import Client

# Ordered most- to least-specific. Markdown bold and stray punctuation are common,
# so the patterns tolerate **Score:** 8, "Final score = 8", "Score of the answer: 8".
SCORE_PATTERNS = [
    re.compile(
        r"(?:\*{0,2})\s*(?:final\s+|overall\s+)?score(?:\s+of\s+(?:the\s+)?[\w\s]{0,20}?)?\s*"
        r"(?:\*{0,2})\s*[:=]\s*(?:\*{0,2})\s*([0-9]{1,2}(?:\.[0-9]+)?)",
        re.IGNORECASE,
    ),
    re.compile(r"\b([0-9]{1,2}(?:\.[0-9]+)?)\s*/\s*10\b"),
]
# Last resort: a bare number on its own line near the end of the reply.
TRAILING_NUM_RE = re.compile(r"(?:^|\n)\s*(?:\*{0,2})\s*([0-9]{1,2}(?:\.[0-9]+)?)\s*(?:\*{0,2})\s*$")


def parse_score(text: Optional[str]) -> float:
    """
    Extract the 1-10 score. Returns NaN when it cannot be parsed.

    NaN rather than 0.0 is deliberate: the original WideDeep script writes 0.0
    after repeated parse failures, which silently penalises a model for a JUDGE
    formatting glitch as if it had produced a terrible answer. NaN is excluded
    from means instead, and the parse-failure rate is reported as a diagnostic.
    """
    if not text:
        return math.nan

    candidates: List[str] = []
    for pat in SCORE_PATTERNS:
        # Take the LAST match: models often restate the rubric bands ("1-2: ...")
        # before giving their actual verdict.
        found = pat.findall(text)
        if found:
            candidates.append(found[-1])
            break
    if not candidates:
        m = TRAILING_NUM_RE.search(text.rstrip())
        if m:
            candidates.append(m.group(1))
    if not candidates:
        return math.nan

    try:
        val = float(candidates[-1])
    except ValueError:
        return math.nan
    if not (1.0 <= val <= 10.0):
        return math.nan
    return val


RETRY_NUDGE = (
    "Your previous reply did not contain a parseable score. "
    "Reply again, in at most 2 short sentences of evidence, and end with a final line "
    "in exactly this form:\nScore: <integer from 1 to 10>"
)


def score_with_retry(
    client: Client,
    messages: List[dict],
    cfg: "JudgeConfig",
) -> tuple[float, str, bool]:
    """
    Call the judge and parse a score, retrying briefly on an unparseable reply.

    Returns (score, content, was_truncated). Distinguishes the two failure modes
    that look identical downstream: the reply was cut off by max_tokens, versus
    the model simply ignored the output format.
    """
    convo = list(messages)
    last_content = ""
    truncated = False

    extra_body = {} if cfg.think is None else {"think": cfg.think}
    if cfg.num_ctx:
        extra_body["options"] = {"num_ctx": cfg.num_ctx}
    for attempt in range(cfg.parse_retries + 1):
        comp = client.complete(
            convo, temperature=cfg.temperature, max_tokens=cfg.max_tokens,
            extra_body=extra_body or None,
        )
        if comp is None:
            return math.nan, last_content, truncated

        last_content = comp.text
        truncated = truncated or comp.truncated
        score = parse_score(comp.text)
        if not math.isnan(score):
            return score, comp.text, truncated

        if attempt < cfg.parse_retries:
            # Feed the failed reply back and ask for the format explicitly.
            convo = list(messages) + [
                {"role": "assistant", "content": comp.text[-2000:]},
                {"role": "user", "content": RETRY_NUDGE},
            ]

    return math.nan, last_content, truncated


@dataclass
class NeuronResult:
    aspect_key: str
    layer: int
    score: float
    content: str
    truncated: bool = False


@dataclass
class JudgeResult:
    """All raw scores for one (sample, response) unit."""
    sample_id: str
    response_idx: int
    neurons: List[NeuronResult] = field(default_factory=list)

    def scores_by_aspect(self, layer: Optional[int] = None) -> Dict[str, float]:
        """Mean score per aspect. layer=None averages across layers."""
        buckets: Dict[str, List[float]] = {}
        for n in self.neurons:
            if layer is not None and n.layer != layer:
                continue
            if math.isnan(n.score):
                continue
            buckets.setdefault(n.aspect_key, []).append(n.score)
        return {k: sum(v) / len(v) for k, v in buckets.items() if v}

    def overall(self, layer: Optional[int] = None) -> float:
        per_aspect = self.scores_by_aspect(layer=layer)
        if not per_aspect:
            return math.nan
        return sum(per_aspect.values()) / len(per_aspect)

    @property
    def n_parse_failures(self) -> int:
        return sum(1 for n in self.neurons if math.isnan(n.score))

    @property
    def n_truncated(self) -> int:
        return sum(1 for n in self.neurons if n.truncated)

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "response_idx": self.response_idx,
            "prompt_version": PROMPT_VERSION,
            "neurons": [
                {
                    "aspect": n.aspect_key,
                    "layer": n.layer,
                    "score": None if math.isnan(n.score) else n.score,
                    "truncated": n.truncated,
                    "content": n.content,
                }
                for n in self.neurons
            ],
        }


@dataclass
class JudgeConfig:
    aspects: List[Aspect]
    n_layers: int = 2
    window_size: int = 2   # how many neighbouring neurons a neuron sees in deep layers
    temperature: float = 0.0
    # 512 was too small: verbose judges hit the cap mid-explanation and never emitted
    # the score line, which showed up as a 60% parse-failure rate on the first pilot.
    # NOTE: measured behaviour on deepseek-v4-flash is that raising this cap makes the
    # judge write LONGER replies rather than merely safer ones (512 -> 0% usable,
    # 1024 -> ~75-token replies, 4096 -> ~769-token replies and truncation returning).
    # Verify cost on a 20-sample pilot after changing it.
    max_tokens: int = 8192
    parse_retries: int = 2
    keep_content: bool = True
    # Request the judge to reason before scoring (Ollama's `think` param -- only
    # takes effect via the native-API client, see OllamaNativeClient). None means
    # "don't ask either way," matching a provider/model's own default.
    think: Optional[bool] = None
    # Ollama-only context window (see generate.py's own num_ctx for the same
    # rationale). Left unset, Ollama predicts a "safe" num_ctx per request from the
    # prompt -- observed in practice to sometimes predict enormous values (e.g.
    # 131072) that don't fit in VRAM, forcing a model evict-and-reload on every
    # such request. That reload, from this pod's network-mounted model store, can
    # exceed Ollama's own load timeout and surface as an opaque 500 mid-run. An
    # explicit, modest cap avoids the auto-sizing path entirely.
    num_ctx: Optional[int] = None


def _neighbours(i: int, n: int, window: int) -> List[int]:
    """Indices of neighbouring neurons, matching the original's sliding window."""
    start = max(i - window + 1, 0)
    end = min(n, i + window)
    return [j for j in range(start, end) if j != i]


def judge_response(
    client: Client,
    query: str,
    response: str,
    dataset: str,
    cfg: JudgeConfig,
    sample_id: str = "",
    response_idx: int = 1,
) -> JudgeResult:
    """Run the full wide/deep network over a single response."""
    result = JudgeResult(sample_id=sample_id, response_idx=response_idx)
    n_aspects = len(cfg.aspects)

    # --- Layer 1 (wide): each aspect assesses independently -------------------
    layer_contents: List[str] = []
    for aspect in cfg.aspects:
        messages = build_layer1_messages(query, response, aspect, dataset)
        score, content, truncated = score_with_retry(client, messages, cfg)
        layer_contents.append(content)
        result.neurons.append(
            NeuronResult(
                aspect_key=aspect.key,
                layer=1,
                score=score,
                content=content if cfg.keep_content else "",
                truncated=truncated,
            )
        )

    # --- Layers 2..n (deep): re-assess after seeing the panel -----------------
    for layer in range(2, cfg.n_layers + 1):
        next_contents: List[str] = []
        for i, aspect in enumerate(cfg.aspects):
            others = [
                layer_contents[j]
                for j in _neighbours(i, n_aspects, cfg.window_size)
                if layer_contents[j]
            ]
            messages = build_layer2_messages(
                query=query,
                response=response,
                aspect=aspect,
                dataset=dataset,
                own_assessment=layer_contents[i],
                other_assessments=others,
            )
            score, content, truncated = score_with_retry(client, messages, cfg)
            next_contents.append(content)
            result.neurons.append(
                NeuronResult(
                    aspect_key=aspect.key,
                    layer=layer,
                    score=score,
                    content=content if cfg.keep_content else "",
                    truncated=truncated,
                )
            )
        layer_contents = next_contents

    return result


def calls_per_response(cfg: JudgeConfig) -> int:
    """Judge calls needed per (sample, response) unit -- useful for cost estimates."""
    return len(cfg.aspects) * cfg.n_layers
