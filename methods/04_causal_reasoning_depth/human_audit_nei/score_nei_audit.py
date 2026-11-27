"""
Scores the NEI human audit: agreement between the human labels and each AI judge, and between the two humans.

Reads the filled NEI_audit_labeller1.xlsx (and NEI_audit_labeller2.xlsx, if filled) and nei_audit_key.json.
Reports Cohen's kappa with a 95% bootstrap interval (2,000 resamples, fixed seed), on two scales:
  3 labels   stated / implied / outside
  2 groups   in paragraph (stated or implied) / outside   <- the grouping the NEI probe actually uses
Writes nei_audit_results.md and nei_audit_results.json next to this file.

Usage (from this folder):  python score_nei_audit.py
"""
import json
import os
import random

from openpyxl import load_workbook

HERE = os.path.dirname(os.path.abspath(__file__))
VALID = ("stated", "implied", "outside")


def read_labels(path):
    if not os.path.exists(path):
        return {}
    ws = load_workbook(path, data_only=True)["Questions"]
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        aid, lab = row[0], (row[4] or "").strip().lower() if row[4] else ""
        if aid and lab in VALID:
            out[aid] = lab
    return out


def two(label):
    return "in_paragraph" if label in ("stated", "implied") else "outside"


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def with_ci(a, b, reps=2000, seed=7):
    k = kappa(a, b)
    rng = random.Random(seed)
    idx = list(range(len(a)))
    boots = []
    for _ in range(reps):
        s = [rng.choice(idx) for _ in idx]
        kb = kappa([a[i] for i in s], [b[i] for i in s])
        if kb == kb:
            boots.append(kb)
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
    agree = sum(x == y for x, y in zip(a, b)) / len(a)
    return {"n": len(a), "kappa": round(k, 3), "ci95": [round(lo, 3), round(hi, 3)], "agreement": round(agree, 3)}


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def probe_agreement(h1, items):
    """Agreement on the questions the NEI scoring actually uses: those where both AI judges agree on the group
    (in_paragraph or outside). Questions the judges disagree on ('uncertain') are left out of the scoring; for those
    only the human's labels are reported."""
    by_group, used = {}, []
    for g in ("in_paragraph", "outside"):
        ids = [i for i in sorted(h1) if items[i]["group"] == g]
        by_group[g] = {"n": len(ids), "match": sum(two(h1[i]) == g for i in ids)}
        used += [(i, g) for i in ids]
    k = sum(two(h1[i]) == g for i, g in used)
    unc = [i for i in sorted(h1) if items[i]["group"] == "uncertain"]
    return {"n": len(used), "match": k, "rate": round(k / len(used), 3) if used else float("nan"),
            "ci95_wilson": wilson(k, len(used)), "by_group": by_group,
            "uncertain_items": {"n": len(unc), "human_in_paragraph": sum(two(h1[i]) == "in_paragraph" for i in unc),
                                "human_outside": sum(two(h1[i]) == "outside" for i in unc)}}


def main():
    key = json.load(open(os.path.join(HERE, "nei_audit_key.json"), encoding="utf-8"))
    items = key["items"]
    h1 = read_labels(os.path.join(HERE, "NEI_audit_labeller1.xlsx"))
    h2 = read_labels(os.path.join(HERE, "NEI_audit_labeller2.xlsx"))
    missing = sorted(set(items) - set(h1))
    if missing:
        print(f"labeller 1 has not labelled {len(missing)} of {len(items)} questions yet: {', '.join(missing)}")
        if len(h1) < 2:
            return
    res = {"n_labelled_by_labeller1": len(h1), "n_double_labelled": len(set(h1) & set(h2)), "comparisons": {}}
    ids = sorted(h1)
    for judge, name in (("gpt41", "GPT-4.1"), ("gemini31pro", "Gemini 3.1 Pro")):
        a = [h1[i] for i in ids]
        b = [items[i][judge] if items[i][judge] in VALID else "missing" for i in ids]
        res["comparisons"][f"human vs {name}, 3 labels"] = with_ci(a, b)
        res["comparisons"][f"human vs {name}, 2 groups"] = with_ci([two(x) for x in a], [two(x) for x in b])
    res["probe_questions"] = probe_agreement(h1, items)
    both = sorted(set(h1) & set(h2))
    if both:
        a, b = [h1[i] for i in both], [h2[i] for i in both]
        res["comparisons"]["labeller 1 vs labeller 2, 3 labels"] = with_ci(a, b)
        res["comparisons"]["labeller 1 vs labeller 2, 2 groups"] = with_ci([two(x) for x in a], [two(x) for x in b])
    json.dump(res, open(os.path.join(HERE, "nei_audit_results.json"), "w", encoding="utf-8"), indent=1)

    lines = ["# NEI human audit: results", "",
             f"Sample: {len(items)} questions from the paper's CausalProbe-2024 E and H samples ({key['sampling']}; seed "
             f"{key['seed']}). The labeller did not see the AI labels. Labelling rule: the same stated / implied / outside "
             f"definition the AI judges were given. Labelled by labeller 1: {len(h1)}; double-labelled: "
             f"{res['n_double_labelled']}.", ""]
    pq = res["probe_questions"]
    lines += [
        "## Agreement on the questions the NEI scoring uses", "",
        "The NEI scoring only uses questions where both AI judges agree on the group (in paragraph or outside). "
        "On those, the human label is compared with the judges' group.", "",
        "| questions | n | human matches the judges' group | 95% CI (Wilson) |", "|---|---|---|---|",
        f"| all used by the scoring | {pq['n']} | {pq['match']} ({pq['rate']:.0%}) | "
        f"{pq['ci95_wilson'][0]:.0%} to {pq['ci95_wilson'][1]:.0%} |"]
    for g, name in (("in_paragraph", "judges: in paragraph"), ("outside", "judges: needs outside facts")):
        b = pq["by_group"][g]
        lines.append(f"| {name} | {b['n']} | {b['match']} ({b['match'] / b['n']:.0%}) | |")
    u = pq["uncertain_items"]
    lines += ["", f"On the {u['n']} questions the two judges disagree on (left out of the scoring), the human labelled "
              f"{u['human_in_paragraph']} as in paragraph and {u['human_outside']} as outside.", "",
              "## Cohen's kappa against each AI judge (all audited questions)", "",
              "| comparison | n | Cohen's kappa | 95% CI | raw agreement |", "|---|---|---|---|---|"]
    for name, r in res["comparisons"].items():
        lines.append(f"| {name} | {r['n']} | {r['kappa']:.2f} | {r['ci95'][0]:.2f} to {r['ci95'][1]:.2f} | {r['agreement']:.0%} |")
    lines += ["", "'2 groups' (in paragraph versus outside) is the grouping the NEI probe uses for scoring; the 3-label "
              "kappa also counts stated-versus-implied differences, which the probe does not use. Intervals are wide "
              "because the sample is small. Single labeller."]
    open(os.path.join(HERE, "nei_audit_results.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
