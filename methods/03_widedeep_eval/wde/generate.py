"""
Stage 1 -- generate responses from the tested models.

Runs against an OpenAI-compatible local server (Ollama by default). One model is
loaded at a time; every model sees identical prompts and identical decoding
settings, because varying decoding per model would make the study measure
configuration rather than model quality.

Reasoning models are handled explicitly: the <think> block is separated from the
final answer at generation time and both are stored, so the same generation can
later be judged with the thinking shown or stripped.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .data import Sample
from .models import GenConfig, ModelSpec

# DeepSeek-R1 and most distills use <think>. A few models use <thinking>.
THINK_PATTERNS = [
    re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<thinking>(.*?)</thinking>", re.DOTALL | re.IGNORECASE),
]
# An opening tag with no closing tag means generation was cut off mid-thought.
OPEN_THINK = re.compile(r"<think(?:ing)?>", re.IGNORECASE)
CLOSE_THINK = re.compile(r"</think(?:ing)?>", re.IGNORECASE)


def split_thinking(text: str) -> Tuple[str, str, bool]:
    """
    Split a reply into (thinking, answer, thinking_was_closed).

    If the model opened a <think> block and never closed it, the generation ran out
    of tokens before producing an answer. That returns an empty answer and
    thinking_was_closed=False, so the caller can flag it rather than silently judging
    an empty string -- the Phase 1 truncation bug in a new disguise.
    """
    if not text:
        return "", "", True

    thinking_parts: List[str] = []
    answer = text
    for pat in THINK_PATTERNS:
        found = pat.findall(answer)
        if found:
            thinking_parts.extend(t.strip() for t in found)
            answer = pat.sub("", answer)

    if thinking_parts:
        return "\n\n".join(thinking_parts), answer.strip(), True

    # No complete block. Was one opened and left unclosed?
    if OPEN_THINK.search(text) and not CLOSE_THINK.search(text):
        opened = OPEN_THINK.search(text)
        return text[opened.end():].strip(), "", False

    return "", text.strip(), True


@dataclass
class GenerationRecord:
    model_id: str
    prompt_id: str
    dataset: str
    query: str
    response_full: str        # everything the model produced
    response_answer_only: str # with any <think> block removed
    thinking: str
    thinking_closed: bool
    finish_reason: str
    truncated: bool
    prompt_tokens: int
    completion_tokens: int
    gen_seconds: float
    gen_config: dict

    @property
    def usable(self) -> bool:
        """False when there is no answer to judge."""
        return bool(self.response_answer_only.strip())

    @property
    def blocked(self) -> bool:
        """The provider's safety filter refused the prompt (e.g. Gemini PROHIBITED_CONTENT)."""
        return self.finish_reason.startswith("content_filter")

    def field(self, name: str) -> str:
        return self.response_full if name == "full" else self.response_answer_only

    def to_dict(self) -> dict:
        return asdict(self)


def _cache_key(model_id: str, prompt_id: str) -> str:
    return f"{model_id}|{prompt_id}"


def load_responses(path: Path) -> Dict[str, GenerationRecord]:
    """Reload finished generations so an interrupted (billed) GPU run resumes."""
    if not path.exists():
        return {}
    out: Dict[str, GenerationRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # tolerate a torn final line
        try:
            r = GenerationRecord(**rec)
        except TypeError:
            continue  # schema drift from an older run
        out[_cache_key(r.model_id, r.prompt_id)] = r
    return out


SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's request directly and completely."
)


def generate_for_model(
    client,
    spec: ModelSpec,
    samples: List[Sample],
    cfg: GenConfig,
    out_path: Path,
    workers: int = 4,
    existing: Optional[Dict[str, GenerationRecord]] = None,
    progress: bool = True,
) -> List[GenerationRecord]:
    """Generate this model's answer to every prompt, appending as it goes."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    existing = existing or {}
    todo = [s for s in samples if _cache_key(spec.id, s.sample_id) not in existing]
    done = [existing[_cache_key(spec.id, s.sample_id)]
            for s in samples if _cache_key(spec.id, s.sample_id) in existing]

    # Per-model override wins over the global default.
    max_tokens = spec.max_tokens if spec.max_tokens else cfg.max_tokens
    # `num_ctx` is an Ollama-only request field (sent as `options.num_ctx`). Every
    # Ollama model in config/models.yaml already sets its own explicitly, so there
    # is no real use for a global fallback here -- and falling back to `cfg.num_ctx`
    # would inject that Ollama-specific field into a non-Ollama provider's request
    # too (e.g. a real OpenAI call) for any model that doesn't set its own.
    num_ctx = spec.num_ctx
    extra_body = {} if spec.think is None else {"think": spec.think}
    if num_ctx:
        extra_body["options"] = {"num_ctx": num_ctx}

    is_ollama = spec.provider in (None, "ollama")
    if progress:
        think_note = "" if spec.think is None else f", think={spec.think}"
        ctx_note = (f", num_ctx={num_ctx}" if num_ctx
                    else (" (num_ctx: server default)" if is_ollama else ""))
        print(f"  {spec.display}: {len(todo)} to generate, {len(done)} cached "
              f"(max_tokens={max_tokens}{think_note}{ctx_note})")
        if not num_ctx and is_ollama:
            print(f"    [warn] no num_ctx set -- Ollama uses its own default, independent of "
                  f"max_tokens, which may be far larger than needed. Check with `ollama ps`.")
    if not todo:
        return done

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fh = out_path.open("a", encoding="utf-8")
    lock = threading.Lock()
    results: List[GenerationRecord] = list(done)

    def work(s: Sample) -> Optional[GenerationRecord]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": s.query},
        ]
        t0 = time.time()
        comp = client.complete(
            messages,
            temperature=cfg.temperature,
            max_tokens=max_tokens,
            top_p=cfg.top_p,
            seed=cfg.seed,
            extra_body=extra_body or None,
        )
        elapsed = time.time() - t0
        if comp is None:
            return None

        thinking, answer, closed = split_thinking(comp.text)
        # If the server returned reasoning separately, that is the thinking -- and
        # `comp.text` is already answer-only. Without this the thinking-shown entry
        # would be byte-identical to the answer-only one.
        if comp.reasoning:
            thinking = comp.reasoning
            answer = comp.text.strip()
            closed = not comp.truncated
        full = (f"<think>{thinking}</think>{answer}"
                if comp.reasoning else comp.text)
        rec = GenerationRecord(
            model_id=spec.id,
            prompt_id=s.sample_id,
            dataset=s.dataset,
            query=s.query,
            response_full=full,
            response_answer_only=answer,
            thinking=thinking,
            thinking_closed=closed,
            finish_reason=comp.finish_reason,
            truncated=comp.truncated,
            prompt_tokens=0,
            completion_tokens=0,
            gen_seconds=round(elapsed, 2),
            gen_config={**cfg.as_dict(), "max_tokens": max_tokens, "num_ctx": num_ctx},
        )
        with lock:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()
        return rec

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(work, s) for s in todo]
            it = as_completed(futures)
            if progress:
                try:
                    from tqdm import tqdm
                    it = tqdm(it, total=len(futures), desc=f"  {spec.id}", leave=False)
                except ImportError:
                    pass
            for fut in it:
                r = fut.result()
                if r is not None:
                    results.append(r)
    finally:
        fh.close()

    return results


def validate_generations(records: List[GenerationRecord], specs: Dict[str, ModelSpec]) -> dict:
    """
    Data-quality gate before spending money on judging.

    Catches the two failure modes that would silently corrupt the leaderboard:
    empty answers (usually a reasoning model that ran out of tokens mid-thought),
    and truncated replies.
    """
    by_model: Dict[str, List[GenerationRecord]] = {}
    for r in records:
        by_model.setdefault(r.model_id, []).append(r)

    report = {"models": [], "ok": True}
    for mid, recs in sorted(by_model.items()):
        spec = specs.get(mid)
        n = len(recs)
        # A provider safety block is empty too, but it is a policy outcome, not the
        # token-budget failure this gate exists to catch -- raising max_tokens and
        # rerunning cannot fix it. Counted separately and does not fail the gate;
        # the judge skips it like any other empty answer.
        blocked = [r for r in recs if r.blocked]
        empty = [r for r in recs if not r.usable and not r.blocked]
        trunc = [r for r in recs if r.truncated]
        unclosed = [r for r in recs if not r.thinking_closed]
        lens = sorted(len(r.response_answer_only) for r in recs)
        row = {
            "model": mid,
            "display": spec.display if spec else mid,
            "n": n,
            "empty_answers": len(empty),
            "blocked": len(blocked),
            "truncated": len(trunc),
            "unclosed_thinking": len(unclosed),
            "median_answer_chars": lens[len(lens) // 2] if lens else 0,
            "mean_gen_seconds": round(sum(r.gen_seconds for r in recs) / n, 2) if n else 0,
        }
        if empty or trunc:
            report["ok"] = False
        report["models"].append(row)
    return report


def render_validation(report: dict) -> str:
    L = ["Generation quality check", ""]
    L.append(f"{'model':32} {'n':>4} {'empty':>6} {'blocked':>8} {'trunc':>6} {'open<think>':>12} "
             f"{'med chars':>10} {'s/gen':>7}")
    for r in report["models"]:
        L.append(f"{r['display'][:32]:32} {r['n']:>4} {r['empty_answers']:>6} "
                 f"{r.get('blocked', 0):>8} {r['truncated']:>6} {r['unclosed_thinking']:>12} "
                 f"{r['median_answer_chars']:>10} {r['mean_gen_seconds']:>7}")
    L.append("")
    n_blocked = sum(r.get("blocked", 0) for r in report["models"])
    if n_blocked:
        L.append(f"NOTE: {n_blocked} response(s) blocked by the provider's safety filter. Not a")
        L.append("  token-budget failure; they are excluded from judging, so the model is")
        L.append("  scored on the remaining prompts. Restate this when reporting its rank.")
        L.append("")
    if report["ok"]:
        L.append("OK: no empty or truncated answers" +
                 (" (blocked ones aside, see NOTE)." if n_blocked else " -- every prompt answered."))
    else:
        L.append("PROBLEM: some responses are empty or truncated.")
        L.append("  Empty answers usually mean a reasoning model ran out of tokens inside")
        L.append("  its <think> block. Raise `max_tokens` in config/models.yaml and rerun")
        L.append("  (cached good generations are kept; only the missing ones are redone).")
        L.append("  Do NOT judge until this is clean -- empty answers would score as")
        L.append("  terrible responses and corrupt that model's ranking.")
    return "\n".join(L)
