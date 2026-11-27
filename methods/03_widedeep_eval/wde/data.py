"""
LLMEval2 loading, label parsing and subsampling.

The exact encoding of the `human` field is not documented in the WideDeep repo,
so `parse_human_label` accepts several plausible encodings and `inspect_dataset`
reports what was actually found. The paper's README gives the ground-truth class
counts (1050 / 1021 / 482 out of 2553), which lets the loader self-check that it
decoded the labels correctly -- run `wde inspect` before trusting any calibration.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

Label = Literal["response1", "response2", "tie", "unknown"]

# Class counts stated in the WideDeep README for LLMEval2.
EXPECTED_COUNTS = {"response1": 1050, "response2": 1021, "tie": 482}
EXPECTED_TOTAL = 2553


@dataclass
class Sample:
    sample_id: str
    query: str
    response1: str
    response2: str
    dataset: str
    human_raw: Any
    human: Label

    def response(self, idx: int) -> str:
        return self.response1 if idx == 1 else self.response2


def parse_human_label(value: Any) -> Label:
    """
    Decode the `human` field into a preference label.

    Handles the encodings LLMEval2-style data plausibly uses:
      [1, 0] / [0, 1] / [1, 1] / [0, 0]   -> per-response preference flags
      1 / 2 / 0                            -> winner index, 0 meaning tie
      "1" / "2" / "tie" / "both"           -> string forms
    """
    if isinstance(value, (list, tuple)) and len(value) == 2:
        a, b = value
        try:
            a, b = float(a), float(b)
        except (TypeError, ValueError):
            return "unknown"
        if a > b:
            return "response1"
        if b > a:
            return "response2"
        return "tie"

    if isinstance(value, bool):
        return "unknown"

    if isinstance(value, (int, float)):
        as_int = int(value)
        if as_int == 1:
            return "response1"
        if as_int == 2:
            return "response2"
        if as_int == 0:
            return "tie"
        return "unknown"

    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("1", "response1", "a", "model1"):
            return "response1"
        if v in ("2", "response2", "b", "model2"):
            return "response2"
        if v in ("0", "tie", "both", "equal", "same"):
            return "tie"
        return "unknown"

    return "unknown"


def _read_records(path: Path) -> List[Dict[str, Any]]:
    """Read either JSON-lines or a single JSON array."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    # Try a single JSON document first (the file is distributed as .json).
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            for key in ("data", "samples", "records"):
                if isinstance(obj.get(key), list):
                    return obj[key]
            return [obj]
    except json.JSONDecodeError:
        pass

    # Fall back to JSON-lines (what the original script assumed).
    records = []
    for i, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: line {i} is not valid JSON ({e})") from e
    return records


def load_llmeval2(path: str | Path) -> List[Sample]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download LLMEval2_benchmark.json.zip from the link in the WideDeep README "
            "and unzip it into data/."
        )

    samples: List[Sample] = []
    for i, rec in enumerate(_read_records(path)):
        missing = [k for k in ("query", "response1", "response2") if k not in rec]
        if missing:
            raise ValueError(f"Record {i} is missing required field(s): {missing}")
        human_raw = rec.get("human")
        samples.append(
            Sample(
                sample_id=str(rec.get("id", i)),
                query=rec["query"],
                response1=rec["response1"],
                response2=rec["response2"],
                dataset=rec.get("dataset", "unknown"),
                human_raw=human_raw,
                human=parse_human_label(human_raw),
            )
        )
    return samples


def inspect_dataset(samples: List[Sample]) -> Dict[str, Any]:
    """Summarise the dataset and check the decoded labels against the paper's counts."""
    label_counts = Counter(s.human for s in samples)
    raw_counts = Counter(
        json.dumps(s.human_raw, sort_keys=True) if isinstance(s.human_raw, (list, dict))
        else str(s.human_raw)
        for s in samples
    )
    dataset_counts = Counter(s.dataset for s in samples)

    decoded = {k: label_counts.get(k, 0) for k in ("response1", "response2", "tie")}
    matches_paper = (
        len(samples) == EXPECTED_TOTAL
        and all(decoded[k] == v for k, v in EXPECTED_COUNTS.items())
    )

    return {
        "n_samples": len(samples),
        "label_counts": dict(label_counts),
        "raw_human_values": dict(raw_counts.most_common(10)),
        "dataset_counts": dict(dataset_counts.most_common()),
        "unknown_labels": label_counts.get("unknown", 0),
        "expected_counts_from_paper": EXPECTED_COUNTS,
        "expected_total_from_paper": EXPECTED_TOTAL,
        "matches_paper_counts": matches_paper,
        "unmapped_task_families": sorted(
            {s.dataset for s in samples} - set(_known_datasets())
        ),
    }


def _known_datasets() -> List[str]:
    from .prompts import DATASET_TO_FRAMING
    return list(DATASET_TO_FRAMING)


def subsample(
    samples: List[Sample],
    n: Optional[int],
    seed: int = 0,
    stratify_by_dataset: bool = True,
    exclude_ties: bool = False,
) -> List[Sample]:
    """
    Take a reproducible subsample.

    Stratifying by dataset matters: LLMEval2 spans 15 task families, and an
    unstratified draw can easily over-represent one of them and skew calibration.
    """
    pool = [s for s in samples if s.human != "unknown"]
    if exclude_ties:
        pool = [s for s in pool if s.human != "tie"]
    if n is None or n >= len(pool):
        return pool

    rng = random.Random(seed)
    if not stratify_by_dataset:
        return rng.sample(pool, n)

    by_ds: Dict[str, List[Sample]] = {}
    for s in pool:
        by_ds.setdefault(s.dataset, []).append(s)
    for group in by_ds.values():
        rng.shuffle(group)

    # Round-robin across task families until we have n samples.
    picked: List[Sample] = []
    keys = sorted(by_ds)
    idx = 0
    while len(picked) < n and any(by_ds[k] for k in keys):
        k = keys[idx % len(keys)]
        if by_ds[k]:
            picked.append(by_ds[k].pop())
        idx += 1
    return picked[:n]


def make_synthetic_dataset(n: int = 24, seed: int = 0) -> List[Sample]:
    """
    Synthetic LLMEval2-shaped data for `wde selftest`, so the pipeline can be
    exercised with no download and no API key.
    """
    rng = random.Random(seed)
    families = ["webgpt", "summeval", "mt-bench", "code-contests", "hh-rlhf", "eli5"]
    good = (
        "This is a thorough response. It addresses the question directly and covers the "
        "main considerations in order:\n- First, it establishes the relevant context.\n"
        "- Second, it works through the reasoning step by step.\n- Third, it notes the "
        "limitations of the approach and where the answer is uncertain.\n"
        "In summary, the key point is that the tradeoffs depend on the specific constraints."
    )
    poor = "Not sure, probably fine."

    samples = []
    for i in range(n):
        ds = families[i % len(families)]
        first_is_better = rng.random() < 0.5
        r1, r2 = (good, poor) if first_is_better else (poor, good)
        label = [1, 0] if first_is_better else [0, 1]
        samples.append(
            Sample(
                sample_id=f"syn-{i}",
                query=f"Synthetic question {i} for the {ds} task family?",
                response1=r1,
                response2=r2,
                dataset=ds,
                human_raw=label,
                human=parse_human_label(label),
            )
        )
    return samples
