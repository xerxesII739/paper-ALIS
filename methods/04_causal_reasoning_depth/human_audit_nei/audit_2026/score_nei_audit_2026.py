"""
Scores the NEI human audit on the CausalProbe2026 sets: agreement between the human labels and the two AI judges.

Reads the filled NEI_audit_2026_labeller1.xlsx and nei_audit_2026_key.json. Reports
  - how often the human label falls in the same group as the judges' group (in paragraph / outside), with a Wilson interval,
    separately for the outside questions and the in-paragraph questions;
  - Cohen's kappa (95% bootstrap interval) against each judge, on 2 groups and on 3 labels.
The sample is built on purpose (all outside questions plus a few in-paragraph ones), so the share of outside questions is
fixed by design; read the per-group rates first and the kappa as secondary.
Writes nei_audit_2026_results.md and nei_audit_2026_results.json next to this file.

Usage (from this folder):  python score_nei_audit_2026.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from score_nei_audit import VALID, read_labels, two, wilson, with_ci  # noqa: E402


def main():
    key = json.load(open(os.path.join(HERE, "nei_audit_2026_key.json"), encoding="utf-8"))
    items = key["items"]
    h = read_labels(os.path.join(HERE, "NEI_audit_2026_labeller1.xlsx"))
    missing = sorted(set(items) - set(h))
    if missing:
        print(f"{len(missing)} of {len(items)} questions are not labelled yet: {', '.join(missing)}")
        return
    ids = sorted(items)
    res = {"n": len(ids), "by_group": {}, "by_dataset": {}, "comparisons": {}}
    for g in ("outside", "in_paragraph"):
        gid = [i for i in ids if items[i]["group"] == g]
        k = sum(two(h[i]) == g for i in gid)
        res["by_group"][g] = {"n": len(gid), "match": k, "rate": round(k / len(gid), 3), "ci95_wilson": wilson(k, len(gid))}
    for d in sorted({items[i]["dataset"] for i in ids}):
        did = [i for i in ids if items[i]["dataset"] == d]
        res["by_dataset"][d] = {g: [sum(two(h[i]) == g for i in did if items[i]["group"] == g),
                                    sum(items[i]["group"] == g for i in did)] for g in ("outside", "in_paragraph")}
    for judge, name in (("gpt41", "GPT-4.1"), ("gemini31pro", "Gemini 3.1 Pro")):
        a = [h[i] for i in ids]
        b = [items[i][judge] if items[i][judge] in VALID else "missing" for i in ids]
        res["comparisons"][f"human vs {name}, 2 groups"] = with_ci([two(x) for x in a], [two(x) for x in b])
        res["comparisons"][f"human vs {name}, 3 labels"] = with_ci(a, b)
    json.dump(res, open(os.path.join(HERE, "nei_audit_2026_results.json"), "w", encoding="utf-8"), indent=1)

    lines = ["# NEI human audit on the CausalProbe2026 sets: results", "",
             f"Sample: {res['n']} questions ({key['sampling']}; seed {key['seed']}). One labeller, who did not see the AI labels. "
             "Labelling rule: the same stated / implied / outside definition the AI judges were given.", "",
             "## Does the human label fall in the judges' group?", "",
             "| judges' group | n | human agrees | 95% CI (Wilson) |", "|---|---|---|---|"]
    for g, name in (("outside", "needs outside facts"), ("in_paragraph", "answer in the paragraph")):
        b = res["by_group"][g]
        lines.append(f"| {name} | {b['n']} | {b['match']} ({b['rate']:.0%}) | {b['ci95_wilson'][0]:.0%} to {b['ci95_wilson'][1]:.0%} |")
    lines += ["", "By dataset (human agrees / questions):", "", "| dataset | outside | in paragraph |", "|---|---|---|"]
    for d, v in res["by_dataset"].items():
        o, p = v["outside"], v["in_paragraph"]
        lines.append(f"| {d} | {o[0]} / {o[1]} | {p[0]} / {p[1]} |" if o[1] or p[1] else "")
    lines += ["", "## Cohen's kappa against each AI judge", "",
              "| comparison | n | Cohen's kappa | 95% CI | raw agreement |", "|---|---|---|---|---|"]
    for name, r in res["comparisons"].items():
        lines.append(f"| {name} | {r['n']} | {r['kappa']:.2f} | {r['ci95'][0]:.2f} to {r['ci95'][1]:.2f} | {r['agreement']:.0%} |")
    lines += ["", "'2 groups' (in paragraph versus outside) is the grouping the NEI probe uses for scoring. The sample is built "
              "on purpose (all outside questions, a small random set of in-paragraph ones), so kappa depends on that mix: "
              "read the per-group rates first. The in-paragraph group is small, so its interval is wide. Single labeller."]
    open(os.path.join(HERE, "nei_audit_2026_results.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
