"""
Human audit of the answer-in-paragraph labels used by the "Not enough information" (NEI) probe.

Builds blind labelling sheets for a stratified random sample of the paper's CausalProbe-2024 questions (E and H samples):
  30 questions = per sample (E, H): 6 'outside', 6 'in_paragraph', 3 'uncertain' (two-judge groups), drawn at random
  with a fixed seed. One labeller (no second labeller, so no human-human agreement is computed).

Outputs (in this folder):
  NEI_audit_labeller1.xlsx   all 30 questions, no AI labels shown
  nei_audit_key.json         audit id -> dataset, item id, GPT-4.1 label, Gemini 3.1 Pro label
                             (do NOT open before labelling is finished)
The labelling rule is the same definition the AI judges were given (check_answer_in_context.py).

Usage (from this folder):  python build_nei_audit_sheet.py [--seed 2026]
"""
import argparse
import json
import os
import random

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PER_SAMPLE = {"outside": 6, "in_paragraph": 6, "uncertain": 3}

RULE = [
    ("stated", "the paragraph says the answer (nearly) outright."),
    ("implied", "the paragraph does not say it outright, but it follows from the paragraph by simple reasoning."),
    ("outside", "it needs knowledge or facts that are NOT in the paragraph."),
]


def build_sheet(path, rows, labeller):
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    ws["A1"] = f"NEI human audit - {labeller}"
    ws["A1"].font = Font(bold=True, size=14)
    lines = [
        "For each question, read the paragraph, the question and the MARKED correct answer, then choose one label in the",
        "'Label' column of the 'Questions' sheet (dropdown). Judge only how the paragraph relates to the marked answer;",
        "do not judge whether the answer is right. Do not look at any AI labels before you finish.",
        "",
        "Labels (same definition the AI judges were given):",
    ] + [f"  {k}: {v}" for k, v in RULE] + [
        "",
        "Optional: add a short note if a question is unclear. Save the file when done (keep the name).",
    ]
    for i, t in enumerate(lines, start=3):
        ws.cell(row=i, column=1, value=t)
    ws.column_dimensions["A"].width = 120

    q = wb.create_sheet("Questions")
    head = ["audit_id", "paragraph", "question", "marked correct answer", "Label", "note"]
    widths = [9, 70, 40, 40, 12, 30]
    for c, (h, w) in enumerate(zip(head, widths), start=1):
        cell = q.cell(row=1, column=c, value=h)
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDDDDD")
        q.column_dimensions[cell.column_letter].width = w
    dv = DataValidation(type="list", formula1='"stated,implied,outside"', allow_blank=True)
    q.add_data_validation(dv)
    for r, row in enumerate(rows, start=2):
        vals = [row["audit_id"], row["paragraph"], row["question"], row["answer"], None, None]
        for c, v in enumerate(vals, start=1):
            cell = q.cell(row=r, column=c, value=v)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        q.cell(row=r, column=5).fill = PatternFill("solid", fgColor="FFF2CC")
        dv.add(f"E{r}")
    q.freeze_panes = "B2"
    wb.active = 1
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    labels = json.load(open(os.path.join(ROOT, "results_paperstyle", "paper_labels_two_judges.json"), encoding="utf-8"))

    picked, double = [], []
    for S in ("E", "H"):
        items = {str(x["id"]): x for x in json.load(open(os.path.join(ROOT, "benchmarks", "CausalProbe2024_sample",
                                                                     f"CausalProbe2024-{S}.sample88.json"), encoding="utf-8"))}
        lab = labels[f"paper-{S}-2024"]
        for g, n in PER_SAMPLE.items():
            pool = sorted(k for k, v in lab.items() if v["group"] == g)
            for k in rng.sample(pool, n):
                x = items[k]
                picked.append({"dataset": f"paper {S}", "item_id": k, "group": g, "gpt41": lab[k]["gpt41"],
                               "gemini31pro": lab[k]["gemini31pro"], "paragraph": x["context"], "question": x["question"],
                               "answer": x[f"choice_{x['answer']}"]})
    rng.shuffle(picked)
    for i, p in enumerate(picked, start=1):
        p["audit_id"] = f"A{i:02d}"

    build_sheet(os.path.join(HERE, "NEI_audit_labeller1.xlsx"), picked, "labeller 1 (all 30 questions)")
    key = {"seed": args.seed, "sampling": "stratified random per paper sample (E, H): "
           + ", ".join(f"{n} {g}" for g, n in PER_SAMPLE.items()) + "; groups from the two AI judges",
           "double_labelled": sorted(double),
           "items": {p["audit_id"]: {k: p[k] for k in ("dataset", "item_id", "group", "gpt41", "gemini31pro")} for p in picked}}
    json.dump(key, open(os.path.join(HERE, "nei_audit_key.json"), "w", encoding="utf-8"), indent=1)
    print(f"{len(picked)} questions -> NEI_audit_labeller1.xlsx")
    print("AI labels kept in nei_audit_key.json (do not open before labelling)")


if __name__ == "__main__":
    main()
