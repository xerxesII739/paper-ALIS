"""
Phase 2 stage 2 -- judge the generated responses.

Reuses the Phase 1 judge unchanged. The only new idea is the *entry*: a
leaderboard row selects which part of a model's output to judge, so one
generation can feed several entries (thinking shown vs stripped).

The judge model is independent of the generation model. Generation typically
runs on a local server; judging may run against an API or a local model. Note
that Phase 1's calibration is a property of one specific judge -- changing the
judge means the reliability numbers no longer apply until it is recalibrated.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .generate import GenerationRecord
from .judge import JudgeConfig, NeuronResult, judge_response
from .models import EntrySpec
from .providers import Client


def entry_fingerprint(judge_model: str, cfg: JudgeConfig, prompt_version: str) -> str:
    """Cached judgements are never reused across a different judging configuration."""
    payload = json.dumps(
        {
            "judge_model": judge_model,
            "aspects": [a.key for a in cfg.aspects],
            "n_layers": cfg.n_layers,
            "window_size": cfg.window_size,
            "temperature": cfg.temperature,
            "prompt_version": prompt_version,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _key(entry_id: str, prompt_id: str, fp: str) -> str:
    return f"{entry_id}|{prompt_id}|{fp}"


@dataclass
class EntryJudgement:
    entry_id: str
    model_id: str
    prompt_id: str
    dataset: str
    field_used: str
    response_chars: int
    neurons: List[NeuronResult] = field(default_factory=list)

    def scores_by_aspect(self) -> Dict[str, float]:
        # Final layer only, matching calibrate.py: a judge's kappa is measured on
        # its last layer, so averaging in earlier layers would score something
        # the calibration never validated. A no-op for 1-layer judging.
        final = max((n.layer for n in self.neurons), default=1)
        buckets: Dict[str, List[float]] = {}
        for n in self.neurons:
            if n.layer != final or math.isnan(n.score):
                continue
            buckets.setdefault(n.aspect_key, []).append(n.score)
        return {k: sum(v) / len(v) for k, v in buckets.items() if v}

    def overall(self) -> float:
        per = self.scores_by_aspect()
        return sum(per.values()) / len(per) if per else math.nan

    @property
    def n_parse_failures(self) -> int:
        return sum(1 for n in self.neurons if math.isnan(n.score))

    def to_dict(self, fingerprint: str) -> dict:
        return {
            "entry_id": self.entry_id,
            "model_id": self.model_id,
            "prompt_id": self.prompt_id,
            "dataset": self.dataset,
            "field_used": self.field_used,
            "response_chars": self.response_chars,
            "fingerprint": fingerprint,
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


def load_judgements(path: Path) -> Dict[str, EntryJudgement]:
    if not path.exists():
        return {}
    out: Dict[str, EntryJudgement] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        ej = EntryJudgement(
            entry_id=rec["entry_id"],
            model_id=rec.get("model_id", ""),
            prompt_id=rec["prompt_id"],
            dataset=rec.get("dataset", "unknown"),
            field_used=rec.get("field_used", "answer_only"),
            response_chars=rec.get("response_chars", 0),
        )
        for n in rec.get("neurons", []):
            ej.neurons.append(
                NeuronResult(
                    aspect_key=n["aspect"],
                    layer=n["layer"],
                    score=math.nan if n["score"] is None else float(n["score"]),
                    content=n.get("content", ""),
                    truncated=bool(n.get("truncated", False)),
                )
            )
        out[_key(rec["entry_id"], rec["prompt_id"], rec.get("fingerprint", ""))] = ej
    return out


def judge_entries(
    client: Client,
    entries: List[EntrySpec],
    responses: Dict[str, GenerationRecord],
    cfg: JudgeConfig,
    out_path: Path,
    workers: int = 8,
    progress: bool = True,
) -> List[EntryJudgement]:
    """
    Judge every (entry, prompt) pair.

    `responses` is keyed "model_id|prompt_id" as written by generate.py.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from .prompts import PROMPT_VERSION

    # A judge declared `same_model_as` another caches under that model's name (judges.py).
    fp = entry_fingerprint(getattr(client, "fingerprint_model", client.model), cfg, PROMPT_VERSION)
    existing = load_judgements(out_path)

    # Build the work list, skipping anything already judged under this config.
    units = []
    skipped_empty = 0
    for e in entries:
        for gkey, rec in responses.items():
            if rec.model_id != e.model:
                continue
            text = rec.field(e.field)
            if not text.strip():
                # An empty response is a generation failure, not a bad answer.
                # Judging it would score it as terrible and corrupt the ranking.
                skipped_empty += 1
                continue
            if _key(e.id, rec.prompt_id, fp) in existing:
                continue
            units.append((e, rec, text))

    total = sum(1 for e in entries for r in responses.values() if r.model_id == e.model)
    if progress:
        print(f"Judging {len(entries)} entries over {len(responses)} generations")
        print(f"  {len(units)} to judge, {total - len(units) - skipped_empty} cached, "
              f"{skipped_empty} skipped (empty response)")
        print(f"  ~{len(units) * len(cfg.aspects) * cfg.n_layers:,} judge calls")

    results = list(existing.values())
    if not units:
        return results

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fh = out_path.open("a", encoding="utf-8")
    lock = threading.Lock()

    def work(unit):
        e, rec, text = unit
        jr = judge_response(
            client=client,
            query=rec.query,
            response=text,
            dataset=rec.dataset,
            cfg=cfg,
            sample_id=rec.prompt_id,
            response_idx=1,
        )
        ej = EntryJudgement(
            entry_id=e.id,
            model_id=e.model,
            prompt_id=rec.prompt_id,
            dataset=rec.dataset,
            field_used=e.field,
            response_chars=len(text),
            neurons=jr.neurons,
        )
        with lock:
            fh.write(json.dumps(ej.to_dict(fp), ensure_ascii=False) + "\n")
            fh.flush()
        return ej

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(work, u) for u in units]
            it = as_completed(futures)
            if progress:
                try:
                    from tqdm import tqdm
                    it = tqdm(it, total=len(futures), desc="judging")
                except ImportError:
                    pass
            for fut in it:
                results.append(fut.result())
    finally:
        fh.close()

    return results
