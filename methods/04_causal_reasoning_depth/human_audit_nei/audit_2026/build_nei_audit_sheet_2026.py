"""
Human audit of the answer-in-paragraph labels, on OUR CausalProbe2026 sets (the sets the "Not enough information" probe is scored on).

Sample (50 questions, one labeller, blind):
  38 'outside'      all questions both AI judges labelled outside in restored-all E (20) and restored-all H (18)
  12 'in_paragraph' 3 each from new E, new H, restored-all E, restored-all H (both judges: stated or implied),
                    drawn at random with a fixed seed; a question that appears in two sets is used once.

Outputs (in this folder):
  NEI_audit_2026_labeller1.xlsx   all 50 questions, shuffled, no AI labels and no set names shown
  nei_audit_2026_key.json         audit id -> dataset, item id, GPT-4.1 label, Gemini 3.1 Pro label, group
                                  (do NOT open before labelling is finished)
The labelling rule is the same definition the AI judges were given (check_answer_in_context.py).

Usage (from this folder):  python build_nei_audit_sheet_2026.py [--seed 2026]
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIT = os.path.dirname(HERE)
ROOT = os.path.dirname(AUDIT)
sys.path.insert(0, AUDIT)
from build_nei_audit_sheet import build_sheet  # noqa: E402

SETS = {"new-E": "CausalProbe2026-PaperStyle-E2/v3full/E.json",
        "new-H": "CausalProbe2026-PaperStyle-H2/v2full/H.json",
        "restoredall-E": "CausalProbe2026-PaperStyle-RestoredAll/E.json",
        "restoredall-H": "CausalProbe2026-PaperStyle-RestoredAll/H.json"}
OUTSIDE_FROM = ("restoredall-E", "restoredall-H")
N_IN_PER_SET = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    labels = json.load(open(os.path.join(ROOT, "results_paperstyle", "our_labels_two_judges.json"), encoding="utf-8"))
    items = {s: {str(x["id"]): x for x in json.load(open(os.path.join(ROOT, "benchmarks", p), encoding="utf-8"))}
             for s, p in SETS.items()}

    def pick(s, k):
        x, lab = items[s][k], labels[s][k]
        return {"dataset": s, "item_id": k, "group": lab["group"], "gpt41": lab["gpt41"], "gemini31pro": lab["gemini31pro"],
                "paragraph": x["context"], "question": x["question"], "answer": x[f"choice_{x['answer']}"]}

    picked, used = [], set()
    for s in OUTSIDE_FROM:
        for k in sorted((k for k, v in labels[s].items() if v["group"] == "outside"), key=int):
            picked.append(pick(s, k))
            used.add(items[s][k]["context"])
    n_outside = len(picked)
    for s in SETS:
        pool = [k for k in sorted((k for k, v in labels[s].items() if v["group"] == "in_paragraph"), key=int)
                if items[s][k]["context"] not in used]
        for k in rng.sample(pool, N_IN_PER_SET):
            picked.append(pick(s, k))
            used.add(items[s][k]["context"])
    rng.shuffle(picked)
    for i, p in enumerate(picked, start=1):
        p["audit_id"] = f"B{i:02d}"

    build_sheet(os.path.join(HERE, "NEI_audit_2026_labeller1.xlsx"), picked, "labeller 1 (all 50 questions, CausalProbe2026)")
    key = {"seed": args.seed,
           "sampling": f"all {n_outside} outside questions in restored-all E and H (both judges agree) + {N_IN_PER_SET} in-paragraph "
                       f"questions (both judges agree) at random from each of new E, new H, restored-all E, restored-all H",
           "items": {p["audit_id"]: {k: p[k] for k in ("dataset", "item_id", "group", "gpt41", "gemini31pro")} for p in picked}}
    json.dump(key, open(os.path.join(HERE, "nei_audit_2026_key.json"), "w", encoding="utf-8"), indent=1)
    print(f"{len(picked)} questions ({n_outside} outside + {len(picked) - n_outside} in paragraph) -> NEI_audit_2026_labeller1.xlsx")
    print("AI labels kept in nei_audit_2026_key.json (do not open before labelling)")


if __name__ == "__main__":
    main()
