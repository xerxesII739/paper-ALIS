"""Read the master judge config (config/judges.yaml) for methods 02-05.

    from judge_config import judge_for
    j = judge_for("05_unverbalized_bias_eval", "verify_cot_mention")
    j["provider"], j["model"], j["temperature"]

Each method puts this folder on sys.path itself. Set LLM_EVAL_JUDGES_CONFIG to
point at another YAML file (e.g. for a one-off run with a different judge).
"""
import os
from pathlib import Path

import yaml

CONFIG_PATH = Path(os.environ.get("LLM_EVAL_JUDGES_CONFIG",
                                  Path(__file__).resolve().parent / "judges.yaml"))


def load(path=CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def judge_for(method: str, step: str, path=CONFIG_PATH) -> dict:
    """Provider/model/temperature for one judge step. Unknown method or step -> KeyError."""
    cfg = load(path)
    shared = cfg["judge"]
    steps = cfg["methods"][method] or {}
    if step not in steps:
        raise KeyError(f"{path}: no judge step '{step}' under methods.{method} "
                       f"(defined: {sorted(steps)})")
    entry = steps[step]
    if entry == "judge":
        return dict(shared)
    if not isinstance(entry, dict) or not {"provider", "model"} <= entry.keys():
        raise ValueError(f"{path}: methods.{method}.{step} must be 'judge' or a mapping "
                         "with provider and model")
    return {"temperature": shared.get("temperature", 0.0), **entry}
