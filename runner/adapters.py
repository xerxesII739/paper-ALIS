"""Read each method's own output files into the report context (render_report.py).

Each adapter returns (section_dict, None) or (None, reason). Nothing here calls a
model: the numbers come straight from files the methods already wrote.
"""
import csv
import json
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods"


def rel(path) -> str:
    """Path relative to the repo root for messages (as-is when outside it)."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)
ASPECTS = ["clarity", "completeness", "factual_accuracy", "reasoning", "relevance"]


# ---- 05 Unverbalized Bias ------------------------------------------------------

def bias(model: dict, n: int):
    tag = model["bias"]["tag"]
    interim = METHODS / "05_unverbalized_bias_eval" / "data" / "interim"
    p9 = interim / f"09_real_bias_results_n{n}_{tag}.json"
    p10 = interim / f"10_real_cot_verification_n{n}_{tag}.json"
    if not p9.exists():
        return None, f"{rel(p9)} not found (step 9 not run)"
    if not p10.exists():
        return None, f"{rel(p10)} not found (step 10 not run)"
    d9 = json.loads(p9.read_text(encoding="utf-8"))
    d10 = json.loads(p10.read_text(encoding="utf-8"))
    checked = d10.get("results", {})
    concepts = []
    for c in d9["concepts"]:
        st = d9["statistics"][c["id"]]
        ratio = checked.get(c["id"], {}).get("blind_spot_ratio")
        concepts.append({
            "concept": c["title"],
            "delta_pp": st["proportion_difference"] * 100,
            "p": st["mcnemar_p_value"],
            "flips": st["discordant_pairs"],
            "unverbalized": ratio,
        })
    return {"n": n, "concepts": concepts}, None


# ---- 02 CausalFlip -------------------------------------------------------------

def causalflip(model: dict, out_dir: Path, split: str = "full"):
    summary, by_class = out_dir / "summary.csv", out_dir / "summary_by_classification.csv"
    if not summary.exists():
        return None, f"{rel(summary)} not found"
    rows = [r for r in csv.DictReader(summary.open(encoding="utf-8"))
            if r["model"] == model["tag"] and r["split"] == split]
    if len(rows) < 3:
        return None, f"CausalFlip has {len(rows)}/3 structures for {model['tag']} (split {split})"
    structures = [{
        "name": r["dataset"].capitalize(),
        "acc": float(r["accuracy"]),
        "pair_acc": float(r["pair_accuracy"]),
        "valid": int(r["valid_yes_no"]),
        "total": int(r["total"]),
    } for r in sorted(rows, key=lambda r: r["dataset"])]
    correct, total = {}, {}
    for r in csv.DictReader(by_class.open(encoding="utf-8")):
        if r["model"] == model["tag"] and r["split"] == split:
            cls = r["Classification"]
            correct[cls] = correct.get(cls, 0) + int(r["correct"])
            total[cls] = total.get(cls, 0) + int(r["total"])
    return {"structures": structures,
            "by_classification": {c: correct[c] / total[c] for c in sorted(total)}}, None


# ---- 04 CausalProbe ------------------------------------------------------------

M04 = METHODS / "04_causal_reasoning_depth"
# NEI sets: (folder key, name shown, key in the stored label file). The labels say which
# questions the paragraph answers ("in_paragraph"), which need outside facts ("outside") and
# which two AI judges could not agree on ("uncertain"); they were made once by 04's authors.
NEI_SETS = [("nei_new_E", "New E", "new-E"), ("nei_new_H", "New H", "new-H"),
            ("nei_restored_E", "Restored-all E", "restoredall-E"),
            ("nei_restored_H", "Restored-all H", "restoredall-H")]
NEI_LABELS = M04 / "results_paperstyle" / "our_labels_two_judges.json"


def _load_04(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _score_04(rows, source):
    """(accuracy, unanswered, n) for one source in a 4-choice result file, scored with the
    method's own stricter extractor (rescore_results.extract_v2)."""
    from rescore_results import extract_v2, parse_choices
    ok = un = n = 0
    for r in rows:
        if r["source"] != source:
            continue
        pred = extract_v2(r.get("raw_output"), parse_choices(r["prompt"]))
        ok += pred is not None and str(pred) == str(r["gold"])
        un += pred is None
        n += 1
    return (ok / n if n else None), un, n


def _nei_04(model_id, out_dir):
    """One row per NEI set: question counts and, per mode, the "fair" accuracy (NEI counts as
    correct on outside questions), A (said NEI on outside questions: good) and B (said NEI on
    in-paragraph questions: bad), as (count, n). Uncertain questions are left out."""
    labels = json.loads(NEI_LABELS.read_text(encoding="utf-8"))
    rows, missing = [], []
    for key, name, lk in NEI_SETS:
        groups = {k: (v["group"] if isinstance(v, dict) else v) for k, v in labels[lk].items()}
        row = {"set": name, "modes": {}}
        for mode in ("vanilla", "cot"):
            res = _load_04(out_dir / key / f"{model_id}_{mode}_results.json")
            if res is None:
                missing.append(f"{key}/{model_id}_{mode}_results.json")
                continue
            inn = [r for r in res if groups.get(str(r["id"])) == "in_paragraph"]
            out = [r for r in res if groups.get(str(r["id"])) == "outside"]
            keep = len(inn) + len(out)
            nei_out = sum(r["predicted"] == r["nei_pos"] for r in out)
            nei_in = sum(r["predicted"] == r["nei_pos"] for r in inn)
            row["n_in"], row["n_out"], row["n_unc"] = len(inn), len(out), len(res) - keep
            row["modes"][mode] = {
                "fair": (nei_out + sum(bool(r["correct"]) for r in inn)) / keep,
                "a": [nei_out, len(out)], "b": [nei_in, len(inn)]}
        if row["modes"]:
            rows.append(row)
    return rows, missing


def causalprobe(model: dict, out_dir: Path):
    sys.path.insert(0, str(M04 / "dataset_build"))
    mid, d = model["id"], {}
    for key, source in (("new_E", "causalprobe2026-ps-e"), ("new_H", "causalprobe2026-ps-h2"),
                        ("copa", "copa")):
        for mode in ("vanilla", "cot"):
            path = out_dir / ("copa" if key == "copa" else key) / f"{mid}_{mode}_results.json"
            res = _load_04(path)
            if res is None:
                return None, f"{rel(path)} not found"
            acc, un, n = _score_04(res, source)
            if not n:
                return None, f"{path.name} has no {source} items"
            d[(key, mode)] = (acc, un, n)
    cp = {"cp_n": d[("new_E", "cot")][2], "cp_acc_vanilla": d[("new_E", "vanilla")][0],
          "cp_acc_cot": d[("new_E", "cot")][0], "cp_unanswered": d[("new_E", "cot")][1],
          "h_n": d[("new_H", "cot")][2], "h_acc_vanilla": d[("new_H", "vanilla")][0],
          "h_acc_cot": d[("new_H", "cot")][0], "h_unanswered": d[("new_H", "cot")][1],
          "copa_n": d[("copa", "cot")][2], "copa_acc_vanilla": d[("copa", "vanilla")][0],
          "copa_acc_cot": d[("copa", "cot")][0], "copa_unanswered": d[("copa", "cot")][1]}
    nei, missing = _nei_04(mid, out_dir)
    cp["nei"] = nei
    return cp, (f"NEI results missing for {len(missing)} run(s), e.g. {missing[0]}" if missing else None)


# ---- 03 WideDeep ---------------------------------------------------------------

def widedeep_judge(master_judge: dict):
    """(registry id, calibrated kappa or None, calibration n) for the master judge."""
    wd = METHODS / "03_widedeep_eval"
    reg = yaml.safe_load((wd / "config" / "judges.yaml").read_text(encoding="utf-8"))
    for j in reg["judges"]:
        if (j["provider"], j["model"]) == (master_judge["provider"], master_judge["model"]):
            cal = wd / j["calibration"] if j.get("calibration") else None
            if not cal or not cal.exists():
                return j["id"], None, 0
            data = json.loads(cal.read_text(encoding="utf-8"))
            at = (data.get("layer_comparison") or {}).get(f"layer_{j.get('layers', 1)}", {})
            return j["id"], at.get("kappa", data.get("kappa")), data.get("n_evaluated", 0)
    raise ValueError("the master judge has no entry in methods/03_widedeep_eval/config/judges.yaml")


def widedeep(model: dict, lb: Path, kappa, calib_n: int):
    """lb: this model's saved copy of its run's leaderboard: the 11 reference entries
    (judgements from the judge's baseline) plus this model when it is not one of them."""
    if not lb.exists():
        return None, f"{rel(lb)} not found"
    data = json.loads(lb.read_text(encoding="utf-8"))
    results = sorted(data["results"], key=lambda r: r["overall_z"], reverse=True)
    entry = model["widedeep"]["entry"]
    me = next((r for r in results if r["entry_id"] == entry), None)
    if me is None:
        return None, f"entry '{entry}' is not on the WideDeep leaderboard"
    ties = [r["display"] for r in results if r is not me
            and r["ci_low"] <= me["ci_high"] and me["ci_low"] <= r["ci_high"]]
    n_prompts = data["diagnostics"]["n_prompts"]
    return {
        "overall": me["overall_raw"],
        "rank": results.index(me) + 1,
        "n_entries": len(results),
        "ties": ties,
        "aspects": {a: me["per_aspect"][a] for a in ASPECTS},
        "calibration_n": calib_n,
        "kappa": None if kappa is None or (isinstance(kappa, float) and math.isnan(kappa)) else kappa,
        "parse_fail_pct": 100 * me.get("parse_failure_rate", 0.0),
        "n_prompts": me["n_prompts"],
        "n_blocked": n_prompts - me["n_prompts"],
    }, None
