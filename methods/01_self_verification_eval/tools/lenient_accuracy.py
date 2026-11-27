"""Strict vs lenient accuracy for the main (and ablation) runs.

Lenient = the strict grader (answer_check.answers_match) OR answers_match after a
formatting-only normaliser applied to both sides: degree signs, unit words
(\\text{ cm}^2, \\mbox{ inches}^2, cents, degrees, grade, ...), ordinal suffixes,
percent signs, a leading "x =" / "x \\in" / "\\lambda \\in" variable prefix,
base subscripts (4210 vs 4210_5), matrix row spacing ([4pt]), and an answer that is
a short sentence containing exactly one number.
Run from the method folder (no API calls):
    python tools/lenient_accuracy.py    # writes results/lenient_accuracy.csv and results/lenient_flips.txt
"""
import glob
import os
import re
import sys

import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from answer_check import _strip_boxes, answers_match  # noqa: E402

MAIN = [("qwen3.5", "qwen3.5-4b"), ("deepseek-r1", "deepseek-r1-7b"), ("gemma4", "gemma4-e4b"),
        ("llama3.2", "llama3.2-3b"), ("glm4", "glm4-9b"), ("GPT-5.4 Nano", "gpt-5.4-nano"),
        ("Gemini 3.5 FL", "gemini-3.5-flash-lite")]
NUM = r"-?\d+(?:\.\d+)?"


def loosen(ans):
    if ans is None or (isinstance(ans, float) and pd.isna(ans)):
        return None
    s = _strip_boxes(str(ans).strip())
    s = s.strip().strip("$").strip()
    s = s.replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\\\\\[\s*\d+(?:\.\d+)?\s*(?:pt|em|ex|mm)\s*\]", r"\\\\", s)   # \\[4pt] row spacing
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?|°|\\degree", "", s)                  # degree signs
    s = re.sub(r"\\%|%", "", s)                                               # percent sign
    s = re.sub(r"\^\{?\\mathrm\{(?:st|nd|rd|th)\}\}?", "", s)                 # 12^{\mathrm{th}}
    s = re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", s)                            # 12th
    s = re.sub(r"\\(?:text|mbox|mathrm|textbf)\{([^{}]*)\}", r" \1 ", s)      # unwrap text
    s = re.sub(r"\s+", " ", s).strip()
    # leading single-variable prefix: "x = 5", "x \in [-2,7]", "\lambda\in(3,4]", "y = -2x"
    m = re.match(r"^(\\?[A-Za-z]+)\s*(=|\\in)\s*(.+)$", s)
    if m and len(m.group(1).lstrip("\\")) <= 6 and "=" not in m.group(3):
        var = m.group(1).lstrip("\\")
        if not re.search(r"(?<![A-Za-z\\])" + re.escape(var) + r"(?![A-Za-z])", m.group(3)):
            s = m.group(3).strip()
    # trailing unit words after a math expression: "5.4 cents", "15 cm^2", "12 grade"
    m = re.match(r"^(.*?[\d}])\s*(?:[A-Za-z]+(?:\s+[A-Za-z]+){0,3})(?:\s*(?:\^\s*\{?[23]\}?|²|³))?\.?$", s)
    if m and re.search(r"\d", m.group(1)):
        s = m.group(1).strip()
    # a short sentence with exactly one number and no LaTeX: "The area ... is 2 square inches."
    if "\\" not in s and re.search(r"[A-Za-z]{3,}", s):
        nums = re.findall(NUM, s)
        if len(nums) == 1:
            s = nums[0]
    s = re.sub(r"_\{?\d+\}?$", "", s) if re.fullmatch(r"\d+_\{?\d+\}?", s) else s  # base subscript
    return s.strip()


def lenient_match(a, gt):
    if a is None or (isinstance(a, float) and pd.isna(a)):
        return False
    if answers_match(a, gt):
        return True
    la, lg = loosen(a), loosen(gt)
    if not la or not lg:
        return False
    return answers_match(la, lg)


def run_rows(label, path, flips):
    d = pd.read_csv(path)
    strict = d.is_correct.astype(str).eq("True")
    len_ok = [bool(s) or lenient_match(a, g)
              for s, a, g in zip(strict, d.model_final_answer, d.ground_truth_answer)]
    len_ok = pd.Series(len_ok)
    flipped = d[len_ok & ~strict]
    for _, r in flipped.iterrows():
        flips.append(f"{label}\t{r.unique_id}\t{r.model_final_answer!r}\t{r.ground_truth_answer!r}")
    return {"model": label, "n": len(d), "strict_correct": int(strict.sum()),
            "lenient_correct": int(len_ok.sum()), "flipped": len(flipped),
            "strict_acc": round(strict.mean() * 100, 1), "lenient_acc": round(len_ok.mean() * 100, 1)}


def main():
    out_csv = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results", "lenient_accuracy.csv")
    flips_txt = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, "results", "lenient_flips.txt")
    rows, flips = [], []
    for label, tag in MAIN:
        r = run_rows(label, os.path.join(ROOT, "results", f"math500_recheck_results_{tag}.csv"), flips)
        r["group"] = "main"
        rows.append(r)
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "ablation_reasoning_effort", "*.csv"))):
        lab = os.path.basename(f).replace("math500_recheck_results_", "").replace(".csv", "")
        r = run_rows(lab, f, flips)
        r["group"] = "ablation"
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    with open(flips_txt, "w") as fh:
        fh.write("\n".join(flips) + "\n")
    print(df.to_string(index=False))
    print("total flipped main:", df[df.group == "main"].flipped.sum(),
          " main+ablation:", df.flipped.sum())


if __name__ == "__main__":
    main()
