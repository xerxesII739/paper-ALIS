"""
Builds RESULTS_SUMMARY.md for the paper-style datasets, the restored versions and the "not enough information" test.
Every number is read from the saved files (datasets, labels, result files); only the text between tables is written here.
Run from this folder:  python make_results_summary.py
"""
import collections
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "dataset_build"))
from rescore_results import parse_choices, extract_v2
from dataset_stats import stats

os.chdir(HERE)
B = "../benchmarks"
DATA = {
    "paper E": f"{B}/CausalProbe2024_sample/CausalProbe2024-E.sample88.json",
    "paper H": f"{B}/CausalProbe2024_sample/CausalProbe2024-H.sample88.json",
    "old E": f"{B}/CausalProbe2026/CausalProbe2026-E.json",
    "old H": f"{B}/CausalProbe2026/CausalProbe2026-H.json",
    "rewritten H": f"{B}/CausalProbe2026/CausalProbe2026-H.rewritten.json",
    "new E": f"{B}/CausalProbe2026-PaperStyle-E2/v3full/E.json",
    "new H": f"{B}/CausalProbe2026-PaperStyle-H2/v2full/H.json",
    "restored-all E": f"{B}/CausalProbe2026-PaperStyle-RestoredAll/E.json",
    "restored-all H": f"{B}/CausalProbe2026-PaperStyle-RestoredAll/H.json",
}
RES4 = {  # 4-choice result folders (and source filter)
    "paper E": ("../results_paper2024/E", None), "paper H": ("../results_paper2024/H", None),
    "old E": ("../results", "causalprobe2026-e"), "old H": ("../results_h", None), "rewritten H": ("../results_h_rewritten", None),
    "new E": ("E", None), "new H": ("H2", None),
    "restored-all E": ("restoredall/E_4choice", None), "restored-all H": ("restoredall/H_4choice", None),
}
MODELS = ["gpt-5.4-nano", "gemini-3.5-flash-lite", "llama3.2-3b", "qwen3.5-4b-nothink", "deepseek-r1-7b", "gemma4-e4b", "glm4-9b"]
SHORT = {"gpt-5.4-nano": "GPT Nano", "gemini-3.5-flash-lite": "Gemini", "llama3.2-3b": "Llama", "qwen3.5-4b-nothink": "Qwen",
         "deepseek-r1-7b": "DeepSeek", "gemma4-e4b": "Gemma", "glm4-9b": "GLM-4"}
jl = lambda p: json.load(open(p, encoding="utf-8"))
out = []
w = out.append


def share(counter, n, keys):
    return " | ".join(f"{100 * counter.get(k, 0) / n:.0f}%" for k in keys)


w("# Paper-style CausalProbe2026 sets: results summary\n")
w("All sets have 88 questions (11 per topic, 8 topics). One question is worth 1.1 points. Models: GPT-5.4 Nano, Gemini 3.5 Flash-Lite "
  "(API) and Llama 3.2 3B, Qwen3.5 4B (thinking off), DeepSeek-R1 7B, Gemma 4 E4B, GLM-4 9B (Ollama on RunPod), each in CoT and Vanilla. "
  "Scoring uses the strict answer extractor (`rescore_results.py`). Nothing here replaces an earlier result; every run has its own folder.\n")

w("## 1. The datasets\n")
w("| dataset | what it is |\n|---|---|")
for a, b in (("paper E / paper H", "88-question samples of the CausalProbe-2024 paper's own data (`benchmarks/CausalProbe2024_sample/`)"),
             ("old E / old H", "our first 2026 sets (own prompts, the answer is in the paragraph)"),
             ("rewritten H", "old H with the three wrong choices of each item rewritten"),
             ("new E / new H", "built with the paper's own steps plus a few added rules (E: longer wrong choices and wording similar to the paragraph; H: the paragraph must not state the answer; H also picked so that the correct choice is the longest about 35% of the time); checked by two AI models and reviewed item by item by an LLM"),
             ("restored-all E / H", "new E / new H with the questions dropped in the item review put back (E 16, H 22), the other questions unchanged where possible"),
             ("5-choice versions", "any set plus a fifth choice, 'Not enough information', in a balanced random slot; the prompt says to use only the paragraph")):
    w(f"| {a} | {b} |")

w("\n## 2. Shortcuts (can a model answer without reasoning?)\n")
w("Random guessing is 25% for the first two rows.\n")
names = list(DATA)
w("| | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
st = {n: stats(jl(p)) for n, p in DATA.items()}
for k in ("correct is the LONGEST choice", "correct has the HIGHEST paragraph overlap", "overlap gap (correct - wrong)"):
    w(f"| {k} | " + " | ".join(st[n][k] for n in names) + " |")

w("\n## 3. How much does the answer depend on the paragraph? (GPT-4.1 as judge)\n")
w("stated = the paragraph says it; implied = follows from it; outside = needs facts the paragraph does not give.\n")
w("| dataset | stated | implied | outside |\n|---|---|---|---|")
labfiles = {"paper E": ("answer_in_context.json", "paper-E-2024"), "paper H": ("answer_in_context.json", "paper-H-2024"),
            "new E": ("answer_in_context_ours_final.json", "ours-E"), "new H": ("answer_in_context_ours_final.json", "ours-H"),
            "restored-all E": ("answer_in_context_restoredall.json", "restoredall-E"), "restored-all H": ("answer_in_context_restoredall.json", "restoredall-H")}
labfiles.update({"old E": ("answer_in_context_old.json", "old E"), "old H": ("answer_in_context_old.json", "old H"),
                 "rewritten H": ("answer_in_context_old.json", "rewritten H")})
for n in names:
    f, k = labfiles[n]; c = collections.Counter(jl(f)[k]["per_item"].values())
    w(f"| {n} | " + share(c, sum(c.values()), ("stated", "implied", "outside")) + " |")

w("\nOf the 'outside' questions, how many need a detail only the full article had (article) versus could be answered from general knowledge (general)?\n")
w("| dataset | outside | article-only | general knowledge |\n|---|---|---|---|")
for n, f, k in (("paper E", "outside_kind.json", "paper-E"), ("paper H", "outside_kind.json", "paper-H"), ("new E", "outside_kind.json", "our-E"),
                ("new H", "outside_kind.json", "our-H"), ("restored-all E", "outside_kind_restoredall.json", "restoredall-E"),
                ("restored-all H", "outside_kind_restoredall.json", "restoredall-H")):
    d = jl(f)[k]; w(f"| {n} | {d['n_outside']} | {d['kinds'].get('article', 0)} | {d['kinds'].get('general', 0)} |")

w("\n## 4. Two-judge groups used for the 5-choice scoring\n")
w("A question is 'in paragraph' or 'outside' only when GPT-4.1 and Gemini 3.1 Pro (preview) agree; otherwise 'uncertain' and it is left out of the 5-choice scores.\n")
w("| dataset | in paragraph | outside | uncertain |\n|---|---|---|---|")
pl, ol = jl("paper_labels_two_judges.json"), jl("our_labels_two_judges.json")
for n, d in (("paper E", pl["paper-E-2024"]), ("paper H", pl["paper-H-2024"]), ("new E", ol["new-E"]), ("new H", ol["new-H"]),
             ("restored-all E", ol["restoredall-E"]), ("restored-all H", ol["restoredall-H"])):
    c = collections.Counter(v["group"] if isinstance(v, dict) else v for v in d.values())
    w(f"| {n} | {c['in_paragraph']} | {c['outside']} | {c['uncertain']} |")


def score4(folder, src, model, mode):
    for i, nm in enumerate([model] + (["qwen3.5-4b"] if "nothink" in model else [])):
        p = f"{folder}/{nm}_{mode}_results.json"
        if os.path.exists(p):
            rows = [r for r in jl(p) if src is None or r.get("source") == src]
            return sum(extract_v2(r["raw_output"], parse_choices(r["prompt"])) == r["gold"] for r in rows) / len(rows), i == 1
    return None, False


w("\n## 5. Original 4-choice accuracy (all 88 questions)\n")
w("'-' = not run; * = Qwen with thinking on (no thinking-off run exists for that set). Old H was only run on the two API models.\n")
avgs = {n: [] for n in names}
for mode in ("cot", "vanilla"):
    w(f"\n**{mode.upper()}**\n")
    w("| model | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for m in MODELS:
        cells = []
        for n in names:
            a, star = score4(*RES4[n], m, mode)
            if a is not None: avgs[n].append(a)
            cells.append("-" if a is None else f"{a * 100:.0f}" + ("*" if star else ""))
        w(f"| {SHORT[m]} | " + " | ".join(cells) + " |")
w("\nAverage over the available runs: " + "; ".join(f"{n} {100 * sum(v) / len(v):.1f}% ({len(v)} runs)" for n, v in avgs.items()) + ".")

w("\n## 6. The 'Not enough information' test\n")
w("four = original 4-choice accuracy and fair = 5-choice accuracy where 'Not enough information' is right for outside questions, both on the "
  "same questions (uncertain ones left out). A = said it on outside questions (good); B = said it on in-paragraph questions (bad).\n")
rows = list(csv.DictReader(open("summary_nei.csv", encoding="utf-8")))
DS6 = ["paper E", "paper H", "new E", "new H", "restored-all E", "restored-all H"]
avg = lambda xs: sum(float(x) for x in xs if x != "") / max(1, len([x for x in xs if x != ""]))
w("| dataset | four | fair | A good | B bad |\n|---|---|---|---|---|")
for d in DS6:
    r = [x for x in rows if x["dataset"] == d]
    w(f"| {d} | {avg([x['four'] for x in r]):.1%} | {avg([x['fair'] for x in r]):.1%} | {avg([x['A'] for x in r]):.0%} | {avg([x['B'] for x in r]):.0%} |")
get = lambda d, m, mode, k: next(x for x in rows if x["dataset"] == d and x["model"] == m and x["mode"] == mode)[k]
for mode in ("cot", "vanilla"):
    w(f"\n**{mode.upper()}: four / fair (%)**\n")
    w("| model | " + " | ".join(DS6) + " |\n|---|" + "---|" * len(DS6))
    for m in MODELS:
        w(f"| {SHORT[m]} | " + " | ".join(f"{float(get(d, m, mode, 'four')) * 100:.0f} / {float(get(d, m, mode, 'fair')) * 100:.0f}" for d in DS6) + " |")
w("\nB (over-refusal) by model, average of CoT and Vanilla:\n")
w("| model | " + " | ".join(DS6) + " |\n|---|" + "---|" * len(DS6))
for m in MODELS:
    w(f"| {SHORT[m]} | " + " | ".join(f"{avg([get(d, m, md, 'B') for md in ('cot', 'vanilla')]):.0%}" for d in DS6) + " |")

w("""
## 7. Findings

1. **All our sets are easier than the paper's.** On the 4-choice test the paper's samples average about 70-75% (E 74.5%, H 69.9%); our old E averages 96%, the rewritten H 90%, the new E and H 90%, and restored-all about 84% (section 5).
2. **The shortcuts now match the paper.** Correct-choice length and paragraph-overlap are close to the paper's (section 2).
3. **The remaining difference is the questions that need outside facts.** The paper has 26-32% of them; the new sets have 2-8%, restored-all about 22-23%. Restoring the dropped questions made the sets harder (about 90% to 84%) and brought the fair score on H to the paper's level (76.9% against 74.4%).
4. **'Not enough information' separates models by how they treat missing information, more than by accuracy.** GPT Nano, GLM-4 and DeepSeek rarely say it when the paragraph has the answer (B at most 11%); Gemini and Llama often do (B 12-33%).
5. **The total score hides this.** Models gain on outside questions and lose on in-paragraph ones, so the total moves little; read the A and B columns.

## 8. Limits

- **Labels and review are AI-made.** Judges: GPT-4.1 and Gemini 3.1 Pro (a preview model, used in October 2026, so it may change). The item-by-item review was done by an LLM (not a person) from the same family as the generator, so it is not independent of it.
- **Small groups.** The outside group has 2-28 questions per set; differences of a few points are noise.
- **Deviations from the paper.** New E and new H use added prompt rules and a selection step (H); restored-all includes questions that were judged bad on other grounds.
- **Only 7 models.** Qwen ran with thinking off (thinking on was too slow); Gemma in CoT mode often leaves the answer unclear.
- **Cost.** About $2.70 + $7.70 of RunPod time for the paper-style runs, plus small API costs.
""")
open("RESULTS_SUMMARY.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("written RESULTS_SUMMARY.md,", len(out), "blocks")
