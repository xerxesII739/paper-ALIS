"""
Re-scores saved *_results.json files with a stricter answer extractor, without
re-running any model (reads each item's saved prompt + raw_output; gold labels
are only used to compute accuracy, never to pick an answer).

Why: eval_closed_weight.extract_answer_digit() misses answers written as
"the correct answer is:\n\n3. ..." (its marker regex allows "is" OR ":", not
both), then falls back to the LAST digit anywhere -- often a step number
("4. **Conclusion:**") or an out-of-range value -- so CoT accuracy of models
that write long answers was understated. Rules here:

  1. strip <think>...</think>
  2. explicit marker ("answer is: 3", "correct answer choice is 3",
     "answer is Choice 1"), last one wins, accepted only if it is a valid
     choice number for that item
  3. else: the final paragraph names exactly one "Option/Choice N" and has no
     rejecting wording ("contradicts", "not supported", ...)
  4. else: the single choice whose text appears in the final ~400 chars
  5. else: short outputs (<=40 chars, e.g. Vanilla "3.") -> last valid digit
  6. else: unanswered (counts as wrong) -- NOT a guess from a step number

Original files are left untouched. Writes results/summary_rescored.json and
prints old vs new accuracy per run.

Usage:
    python rescore_results.py
"""
import glob
import json
import os
import re
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

MARKER_RE = re.compile(
    r"(?:answer|correct choice|correct answer|correct option)s?"
    r"(?:\s+(?:choice|option))?\s*(?:is)?\s*:?\s*[*<\[(\"']*\s*(?:(?:choice|option)\s*)?(\d)",
    re.IGNORECASE,
)
MENTION_RE = re.compile(r"\b(?:option|choice)\s*(\d)\b", re.IGNORECASE)
REJECT_RE = re.compile(
    r"contradict|incorrect|not (?:supported|mentioned|correct|the)|unsupported|"
    r"wrong|eliminate|rule[sd]? out|irrelevant|does not|doesn't|isn't|is not",
    re.IGNORECASE,
)
CHOICE_LINE_RE = re.compile(r"^(\d)\.\s*(.+)$", re.MULTILINE)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def parse_choices(prompt):
    """{choice_number: text} from the 'Answer Choices:' block of the prompt."""
    block = prompt.split("Answer Choices:", 1)[-1]
    block = re.split(r"Let's think|Pick one choice", block)[0]
    return {int(n): t.strip() for n, t in CHOICE_LINE_RE.findall(block)}


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def extract_v2(raw, choices):
    if not raw:
        return None
    text = THINK_RE.sub("", raw).strip()
    valid = set(choices)

    marks = [int(m.group(1)) for m in MARKER_RE.finditer(text)]
    marks = [m for m in marks if m in valid]
    if marks:
        return marks[-1]

    last_para = text.rsplit("\n\n", 1)[-1] if "\n\n" in text else text[-300:]
    mentions = {int(m) for m in MENTION_RE.findall(last_para)} & valid
    if len(mentions) == 1 and not REJECT_RE.search(last_para):
        return mentions.pop()

    tail = norm(text[-400:])
    hits = [n for n, t in choices.items() if norm(t) and norm(t) in tail]
    if len(hits) == 1:
        return hits[0]

    if len(text) <= 40:
        digits = [int(c) for c in text if c.isdigit() and int(c) in valid]
        if digits:
            return digits[-1]
    return None


def main(results_dir=RESULTS_DIR):
    out = []
    print(f"{'run':36s} {'source':18s} {'old':>7s} {'new':>7s}  unanswered")
    for path in sorted(glob.glob(os.path.join(results_dir, "*_results.json"))):
        with open(path, encoding="utf-8") as f:
            results = json.load(f)
        label = results[0]["model"]
        mode = "vanilla" if path.endswith("_vanilla_results.json") else "cot"
        by_source = {}
        for r in results:
            pred = extract_v2(r.get("raw_output"), parse_choices(r["prompt"]))
            by_source.setdefault(r["source"], []).append(
                (r["correct"], pred is not None and pred == r["gold"], pred is None))
        entry = {"model": label, "mode": mode, "by_source": {}}
        for source, rows in by_source.items():
            n = len(rows)
            old = sum(o for o, _, _ in rows) / n
            new = sum(v for _, v, _ in rows) / n
            unans = sum(u for _, _, u in rows)
            entry["by_source"][source] = {"accuracy_old": old, "accuracy": new,
                                          "correct": sum(v for _, v, _ in rows),
                                          "total": n, "unanswered": unans}
            print(f"{label + ' ' + mode:36s} {source:18s} {old:7.1%} {new:7.1%}  {unans}")
        out.append(entry)
    dest = os.path.join(results_dir, "summary_rescored.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {dest}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=RESULTS_DIR,
                     help="folder holding the *_results.json files (default: ../results)")
    main(ap.parse_args().results_dir)
