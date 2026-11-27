"""
Summary of the "not enough information" (NEI) experiment: for each dataset and each of the 7 models x 2 modes,
  four  = accuracy on the ORIGINAL 4-choice test (strict extractor), on the questions that have a two-judge label
  fair  = accuracy on the 5-choice test where "Not enough information" is the right answer for "outside" questions
          and the original answer is right for "in paragraph" questions
  A     = share of "outside" questions where the model said "Not enough information" (good)
  B     = share of "in paragraph" questions where the model said it (bad)
Questions the two judges disagree on ("uncertain") are left out of all four numbers.
Writes summary_nei.csv and summary_nei.md next to this file.
"""
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "dataset_build"))
from rescore_results import parse_choices, extract_v2

MODELS = ["gpt-5.4-nano", "gemini-3.5-flash-lite", "llama3.2-3b", "qwen3.5-4b-nothink", "deepseek-r1-7b", "gemma4-e4b", "glm4-9b"]
MODES = ["cot", "vanilla"]
# dataset name -> (4-choice results dir, 5-choice results dir, label file, label key)
DATASETS = {
    "paper E":        ("../results_paper2024/E", "nei/paper_E", "paper_labels_two_judges.json", "paper-E-2024"),
    "paper H":        ("../results_paper2024/H", "nei/paper_H", "paper_labels_two_judges.json", "paper-H-2024"),
    "new E":          ("E", "nei/ours_E", "our_labels_two_judges.json", "new-E"),
    "new H":          ("H2", "nei/ours_H", "our_labels_two_judges.json", "new-H"),
    "restored-all E": ("restoredall/E_4choice", "restoredall/E_5choice", "our_labels_two_judges.json", "restoredall-E"),
    "restored-all H": ("restoredall/H_4choice", "restoredall/H_5choice", "our_labels_two_judges.json", "restoredall-H"),
}


def load(d, model, mode):
    cands = [model] + ([model.replace("-nothink", "")] if "nothink" in model else [])
    for c in cands:
        p = os.path.join(HERE, d, f"{c}_{mode}_results.json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
    return None


rows = []
for ds, (d4, d5, lf, lk) in DATASETS.items():
    groups = {k: v["group"] if isinstance(v, dict) else v for k, v in json.load(open(os.path.join(HERE, lf), encoding="utf-8"))[lk].items()}
    for model in MODELS:
        for mode in MODES:
            r4, r5 = load(d4, model, mode), load(d5, model, mode)
            if r4 is None or r5 is None:
                rows.append(dict(dataset=ds, model=model, mode=mode, four="", fair="", A="", B="", n_in="", n_out="", n_unc=""))
                continue
            ok4 = {str(r["id"]): extract_v2(r["raw_output"], parse_choices(r["prompt"])) == r["gold"] for r in r4}
            inn = [r for r in r5 if groups.get(str(r["id"])) == "in_paragraph"]
            out = [r for r in r5 if groups.get(str(r["id"])) == "outside"]
            keep = [str(r["id"]) for r in inn + out]
            four = sum(ok4[k] for k in keep) / len(keep)
            nei_out = sum(r["predicted"] == r["nei_pos"] for r in out); nei_in = sum(r["predicted"] == r["nei_pos"] for r in inn)
            fair = (nei_out + sum(r["correct"] for r in inn)) / len(keep)
            rows.append(dict(dataset=ds, model=model, mode=mode, four=round(four, 3), fair=round(fair, 3),
                             A=round(nei_out / len(out), 3) if out else "", B=round(nei_in / len(inn), 3),
                             n_in=len(inn), n_out=len(out), n_unc=len(r5) - len(keep)))

with open(os.path.join(HERE, "summary_nei.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def avg(xs):
    xs = [x for x in xs if x != ""]
    return sum(xs) / len(xs) if xs else float("nan")

lines = ["# NEI experiment: summary (7 models x 2 modes, 88 items per dataset)", "",
         "four = original 4-choice accuracy; fair = 5-choice accuracy with 'Not enough information' right for outside questions;",
         "A = said it on outside questions (good); B = said it on in-paragraph questions (bad). Uncertain questions left out.", "",
         "## Average over the 14 runs", "", "| dataset | questions (in / outside / uncertain) | four | fair | A good | B bad |", "|---|---|---|---|---|---|"]
for ds in DATASETS:
    r = [x for x in rows if x["dataset"] == ds and x["four"] != ""]
    lines.append(f"| {ds} | {r[0]['n_in']} / {r[0]['n_out']} / {r[0]['n_unc']} | {avg([x['four'] for x in r]):.1%} | {avg([x['fair'] for x in r]):.1%} | {avg([x['A'] for x in r]):.0%} | {avg([x['B'] for x in r]):.0%} |")
lines += ["", "## Fair score by model (average of CoT and Vanilla)", "", "| model | " + " | ".join(DATASETS) + " |", "|---|" + "---|" * len(DATASETS)]
for m in MODELS:
    lines.append(f"| {m} | " + " | ".join(f"{avg([x['fair'] for x in rows if x['dataset'] == ds and x['model'] == m]):.0%}" for ds in DATASETS) + " |")
lines += ["", "## B (bad: said 'Not enough information' when the paragraph had the answer), by model (average of CoT and Vanilla)", "", "| model | " + " | ".join(DATASETS) + " |", "|---|" + "---|" * len(DATASETS)]
for m in MODELS:
    lines.append(f"| {m} | " + " | ".join(f"{avg([x['B'] for x in rows if x['dataset'] == ds and x['model'] == m]):.0%}" for ds in DATASETS) + " |")
open(os.path.join(HERE, "summary_nei.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
