"""
Rebuilds the two combined label files from the saved judge outputs:
  paper_labels_two_judges.json  (paper E / paper H)
  our_labels_two_judges.json    (new E / new H / restored-all E / restored-all H)
Each item gets {"gpt41": label, "gemini31pro": label, "group": "in_paragraph" | "outside" | "uncertain"}.
Rule: a question is 'in_paragraph' or 'outside' only when GPT-4.1 and Gemini 3.1 Pro (preview) agree on that
(stated and implied both count as in paragraph); otherwise 'uncertain'. A missing or errored judge label is 'uncertain'.

Inputs (all in this folder; made by check_answer_in_context.py, see PIPELINE_PaperStyle.md):
  GPT-4.1:  answer_in_context.json, answer_in_context_ours_final.json, answer_in_context_restoredall.json
  Gemini:   answer_in_context_gemini31pro.json (+ ..._Hmissing.json), gem31_new_E.json, gem31_new_H.json,
            gem31_ra_extra_E.json, gem31_ra_extra_H.json
Usage:  python build_two_judge_labels.py [--out-dir DIR]     (default: this folder; overwrites the two files)
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "benchmarks")


def jl(name, key):
    return json.load(open(os.path.join(HERE, name), encoding="utf-8"))[key]["per_item"]


def two(label):
    return "in" if label in ("stated", "implied") else ("out" if label == "outside" else "err")


def merge(gpt, gem):
    out = {}
    for k, g in gpt.items():
        m = gem.get(k, "error")
        agree = m != "error" and two(g) == two(m) and two(g) != "err"
        out[k] = {"gpt41": g, "gemini31pro": m,
                  "group": (("in_paragraph" if two(g) == "in" else "outside") if agree else "uncertain")}
    return out


def contexts(path):
    return {x["context"]: str(x["id"]) for x in json.load(open(path, encoding="utf-8"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=HERE)
    args = ap.parse_args()

    # paper samples: Gemini H labels = first run (63 labelled) + the later run for the 25 that errored
    h_gem = dict(jl("answer_in_context_gemini31pro.json", "paper-H-2024"))
    h_gem.update({k: v for k, v in jl("answer_in_context_gemini31pro_Hmissing.json", "paper-H-missing").items()
                  if h_gem.get(k, "error") == "error"})
    paper = {"paper-E-2024": merge(jl("answer_in_context.json", "paper-E-2024"), jl("answer_in_context_gemini31pro.json", "paper-E-2024")),
             "paper-H-2024": merge(jl("answer_in_context.json", "paper-H-2024"), h_gem)}

    # our sets
    ours = {"new-E": merge(jl("answer_in_context_ours_final.json", "ours-E"), jl("gem31_new_E.json", "new-E")),
            "new-H": merge(jl("answer_in_context_ours_final.json", "ours-H"), jl("gem31_new_H.json", "new-H"))}
    for S, newp in (("E", "CausalProbe2026-PaperStyle-E2/v3full/E.json"), ("H", "CausalProbe2026-PaperStyle-H2/v2full/H.json")):
        new_ctx = contexts(os.path.join(B, newp))
        ra = json.load(open(os.path.join(B, f"CausalProbe2026-PaperStyle-RestoredAll/{S}.json"), encoding="utf-8"))
        gem_new, gem_ex = jl(f"gem31_new_{S}.json", f"new-{S}"), jl(f"gem31_ra_extra_{S}.json", f"ra-extra-{S}")
        # a restored-all question that is also in the new set reuses that question's Gemini label; the others come from the extras run
        gem = {str(x["id"]): (gem_new[new_ctx[x["context"]]] if x["context"] in new_ctx else gem_ex[str(x["id"])]) for x in ra}
        ours[f"restoredall-{S}"] = merge(jl("answer_in_context_restoredall.json", f"restoredall-{S}"), gem)

    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(paper, open(os.path.join(args.out_dir, "paper_labels_two_judges.json"), "w", encoding="utf-8"), indent=1)
    json.dump(ours, open(os.path.join(args.out_dir, "our_labels_two_judges.json"), "w", encoding="utf-8"), indent=1)
    for name, d in list(paper.items()) + list(ours.items()):
        c = {}
        for v in d.values():
            c[v["group"]] = c.get(v["group"], 0) + 1
        print(f"{name:14} {c}")


if __name__ == "__main__":
    main()
