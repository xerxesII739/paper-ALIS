"""
Judge registry.

Calibration (Phase 1) is done once per judge by a maintainer and its result is
shipped in `results/`. `config/judges.yaml` lists the judges that passed the
promotion rule, so a user of `cli.py run` picks one by id and inherits its
calibration -- per-family reliability flags included -- without re-running it.

A judge that is not in the registry can still be named as `provider/model`. It
is "uncalibrated": allowed only with an explicit flag, and the report says so.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# The WideDeep paper's own kappa on LLMEval2. A judge is promoted to the registry
# only if its calibration beats this.
PROMOTION_KAPPA = 0.34


@dataclass(frozen=True)
class JudgeSpec:
    id: str
    provider: str
    model: str
    display: str = ""
    calibration: Optional[str] = None   # path to calibration.json, relative to repo
    baseline: Optional[str] = None      # run dir with responses.jsonl + entry_judgements.jsonl
    self_entry: Optional[str] = None    # leaderboard entry that is this judge's own model
    # Registry id of another entry that is the SAME model snapshot reached through a
    # different provider (e.g. Claude Haiku 4.5 via OpenRouter vs the Anthropic API).
    # Judgements are then cached under that model's name, so this entry reuses its
    # baseline instead of re-judging the panel. Use only for the identical snapshot.
    same_model_as: Optional[str] = None
    think: Optional[bool] = None        # Ollama-only judge settings
    num_ctx: Optional[int] = None
    # WideDeep depth to judge with. Should be whichever layer count gave this
    # judge its calibration kappa -- the two are not independent choices.
    layers: int = 1

    @property
    def calibrated(self) -> bool:
        return bool(self.calibration) and Path(self.calibration).exists()

    def calibration_summary(self) -> dict:
        """kappa / parse-failure / n from the shipped calibration.json, or NaNs.

        kappa is the one measured at the depth this judge runs at. Calibrations
        are 2-layer runs that also record what layer 1 alone scored; the headline
        `kappa` there is the final layer's, which would overstate or understate a
        judge that runs with a different number of layers (deepseek-v4-flash:
        0.468 at 2 layers, 0.492 at the 1 it judges with).
        """
        if not self.calibrated:
            return {"kappa": math.nan, "parse_failure_rate": math.nan, "n": 0}
        data = json.loads(Path(self.calibration).read_text(encoding="utf-8"))
        at_depth = (data.get("layer_comparison") or {}).get(f"layer_{self.layers}", {})
        return {
            "kappa": at_depth.get("kappa", data.get("kappa", math.nan)),
            "parse_failure_rate": data.get("parse_failure_rate", math.nan),
            "n": data.get("n_evaluated", 0),
        }


def load_registry(path: str | Path) -> Tuple[List[JudgeSpec], Optional[str]]:
    """Return (judges, default_id). Missing file -> empty registry."""
    path = Path(path)
    if not path.exists():
        return [], None
    import yaml
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    judges = [JudgeSpec(**j) for j in raw.get("judges", [])]
    ids = [j.id for j in judges]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"{path}: duplicate judge id(s): {sorted(dup)}")
    default = raw.get("default")
    if default and default not in ids:
        raise ValueError(f"{path}: default judge '{default}' is not defined")
    return judges, default


def resolve_judges(
    names: Optional[str],
    registry: List[JudgeSpec],
    default: Optional[str],
    allow_uncalibrated: bool = False,
) -> List[JudgeSpec]:
    """
    Turn a `--judges` string into JudgeSpecs.

    Each comma-separated item is either a registry id, or `provider/model` for a
    judge that was never calibrated. The latter is refused unless
    `allow_uncalibrated` is set, because without calibration nothing says whether
    the judge agrees with humans at all, and no reliability flags exist for it.
    """
    by_id: Dict[str, JudgeSpec] = {j.id: j for j in registry}
    if not names:
        if not default:
            raise ValueError("No judge given and the registry has no default.")
        return [by_id[default]]

    out: List[JudgeSpec] = []
    for item in [s.strip() for s in names.split(",") if s.strip()]:
        if item in by_id:
            out.append(by_id[item])
            continue
        if "/" not in item:
            raise ValueError(
                f"Unknown judge '{item}'. Registry ids: {sorted(by_id)}. "
                "For an uncalibrated judge write provider/model, e.g. openrouter/some-model."
            )
        provider, model = item.split("/", 1)
        if not allow_uncalibrated:
            raise ValueError(
                f"Judge '{item}' has no calibration. Phase 1 kappa is what makes a "
                "leaderboard trustworthy; pass --allow-uncalibrated to proceed anyway "
                "(the report will carry a warning and no per-family reliability flags)."
            )
        out.append(JudgeSpec(id=model.replace(":", "-").replace("/", "-"),
                             provider=provider, model=model, display=model))
    return out


def describe(j: JudgeSpec) -> str:
    cal = j.calibration_summary()
    if j.calibrated:
        return (f"{j.display or j.id} ({j.provider}/{j.model}) -- calibrated, "
                f"kappa {cal['kappa']:.3f}, parse-fail {cal['parse_failure_rate']:.1%}, n={cal['n']}")
    return f"{j.display or j.id} ({j.provider}/{j.model}) -- UNCALIBRATED"
