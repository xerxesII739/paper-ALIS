"""
Paired and per-run statistics used in the paper (no API calls).

All intervals come from one problem-level bootstrap (5,000 resamples, seed 42).
Every run answered the same 500 problems, so the same resampled problem sets
are used for every run, which makes every comparison paired (Koehn 2004).
Two-sided p-values come from the bootstrap distribution of the difference and
are Holm-corrected (Holm 1979) within each metric of each section.

  1. Pairwise FRR, HCR and score between the five main models with
     interpretable rates, and between the three sampled thinking models.
  2. Greedy (main) vs sampled run of each thinking model: accuracy (plus an
     exact McNemar test), unfinished share, checks per problem, share of
     repeated checks, FRR, HCR, decisiveness and score.
  3. Reasoning-effort ablation of the two proprietary models: accuracy (plus
     McNemar), checks per problem, median text length, median time, HCR and
     decisiveness. FRR is not tested: at most two wrong-start checks per level.
  4. Label shares per run with intervals (over decisive checks, all rows):
     Confirmed, wrong start (Fixed + Missed), kept (Confirmed + Missed),
     no fix (Missed + Broke + Confirmed); and decisiveness (completed rows).
  5. Checks and failure: mean checks in wrong vs correct responses (ratio) and
     mean checks at level 5 minus level 1, with intervals.
  6. One-sided bootstrap test of FRR < 50% for the main models.
  7. Distinct checks: each identical check (same context and sentence) counted
     once per response, with the label of its first occurrence. FRR, HCR,
     decisiveness and score per run (main and sampled) with intervals and the
     low-n flag of config.py, and the pairwise tests of section 1 repeated on
     the same resampled problem sets.

The output is printed and written to results/paired_tests.txt.

Run from the method folder:
    python tools/paired_tests.py
Needs pandas, numpy and requests (run_experiment is imported for find_rechecks).
"""
import itertools
import json
import os
import sys
from math import comb

import numpy as np
import pandas as pd

METHOD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, METHOD_DIR)
import config as C  # noqa: E402
import run_experiment as exp  # noqa: E402
from bootstrap_ci import LABELS, per_row_arrays, stats_from_totals  # noqa: E402

N_BOOT = 5000
OUT = os.path.join(C.RESULTS_DIR, "paired_tests.txt")
MAIN_SET = ["gemma4", "qwen", "gemini35flashlite", "gpt5nano", "deepseek"]
SAMPLED_SET = ["gemma4_sampled", "qwen_sampled", "deepseek_sampled"]
PAIRS = [("gemma4", "gemma4_sampled"), ("qwen", "qwen_sampled"), ("deepseek", "deepseek_sampled")]
ABLATION = [  # (label, baseline/first run, second run)
    ("GPT none vs low", "gpt5nano", "gpt5nano_effort-low"),
    ("GPT none vs high(1)", "gpt5nano", "gpt5nano_effort-high-run1"),
    ("GPT none vs high(2)", "gpt5nano", "gpt5nano_effort-high"),
    ("GPT low vs high(2)", "gpt5nano_effort-low", "gpt5nano_effort-high"),
    ("GPT high(1) vs high(2)", "gpt5nano_effort-high-run1", "gpt5nano_effort-high"),
    ("Gemini minimal vs high", "gemini35flashlite", "gemini35flashlite_thinking-high"),
]
SCALE = {"accuracy": 100, "unfinished": 100, "repeated": 100, "FRR": 100, "HCR": 100, "D": 100,
         "score": 1, "checks/problem": 1, "median text": 1, "median time": 1,
         "confirmed": 100, "wrong start": 100, "kept": 100, "no fix": 100,
         "check ratio": 1, "level5-level1": 1}

LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


def check_keys(text):
    """Identity of each check in a response; equal keys mean the same context and sentence."""
    return [(rc["context_before"], rc["sentence"], rc["context_after"])
            for rc in exp.find_rechecks(str(text))]


def repeats(df):
    """Per row: (repeated checks, all checks); a repeat has the same context and sentence."""
    rep, tot = np.zeros(len(df)), np.zeros(len(df))
    for r, text in enumerate(df["full_response"].tolist()):
        keys = check_keys(text)
        tot[r] = len(keys)
        rep[r] = len(keys) - len(set(keys))
    return rep, tot


def distinct_counts(df):
    """Like per_row_arrays counts, but each identical check counted once per response
    (label of its first occurrence). Labels are aligned 1:1 with find_rechecks."""
    counts = np.zeros((len(df), len(LABELS)), dtype=np.int64)
    for r, (uid, text, raw) in enumerate(zip(df["unique_id"], df["full_response"],
                                             df["recheck_labels"])):
        if not isinstance(raw, str):
            continue
        keys, labels = check_keys(text), json.loads(raw)
        assert len(keys) == len(labels), f"{uid}: {len(keys)} checks vs {len(labels)} labels"
        seen = set()
        for key, lab in zip(keys, labels):
            if key not in seen and lab in LABELS:
                counts[r, LABELS.index(lab)] += 1
            seen.add(key)
    return counts


def run_arrays(key, with_repeats=False, with_distinct=False):
    df = pd.read_csv(C.resolve_run(key)["output_path"]).sort_values("unique_id").reset_index(drop=True)
    counts, completed, correct = per_row_arrays(df)
    R = {"ids": df["unique_id"].to_numpy(), "counts": counts, "completed": completed,
         "correct": correct, "comp": counts * completed[:, None],
         "checks": df["num_rechecks"].fillna(0).to_numpy(float),
         "time": df["response_time_sec"].to_numpy(float),
         "text": df["full_response"].fillna("").astype(str).str.len().to_numpy(float),
         "level": df["level"].to_numpy()}
    if with_repeats:
        R["rep"], R["tot"] = repeats(df)
    if with_distinct:
        R["counts_distinct"] = distinct_counts(df)
    return R


def distinct_view(R):
    """The run with label counts replaced by distinct-check counts (everything else shared)."""
    counts = R["counts_distinct"]
    return dict(R, counts=counts, comp=counts * R["completed"][:, None])


def low_n(R):
    """config.py low-n rule on the completed rows: (n, problems, low) for FRR and HCR."""
    comp = R["comp"]
    out = {}
    for m, (a, b) in (("FRR", (0, 2)), ("HCR", (1, 3))):
        per_row = comp[:, a] + comp[:, b]
        n, probs = int(per_row.sum()), int((per_row > 0).sum())
        out[m] = (n, probs, n < C.MIN_N_FOR_RATE or probs < C.MIN_PROBLEMS_FOR_RATE)
    return out


def stats(R, i):
    """All statistics for index array i of shape (B, n); returns dict of (B,) arrays."""
    with np.errstate(invalid="ignore", divide="ignore"):
        s = stats_from_totals(R["comp"][i].sum(axis=-2))
        t = R["counts"][i].sum(axis=-2).astype(float)
        succ, harm, fail, conf = t[..., 0], t[..., 1], t[..., 2], t[..., 3]
        dec = succ + harm + fail + conf
        c, ok, lv = R["checks"][i], R["correct"][i], R["level"][i]
        out = {"FRR": s["frr"], "HCR": s["hcr"], "D": s["decisiveness"], "score": s["score"],
               "accuracy": ok.mean(-1), "unfinished": (~R["completed"])[i].mean(-1),
               "checks/problem": c.mean(-1),
               "median text": np.median(R["text"][i], axis=-1),
               "median time": np.nanmedian(R["time"][i], axis=-1),
               "confirmed": conf / dec, "wrong start": (succ + fail) / dec,
               "kept": (conf + fail) / dec, "no fix": (fail + harm + conf) / dec,
               "check ratio": ((c * ~ok).sum(-1) / (~ok).sum(-1)) / ((c * ok).sum(-1) / ok.sum(-1)),
               "level5-level1": (c * (lv == 5)).sum(-1) / (lv == 5).sum(-1)
               - (c * (lv == 1)).sum(-1) / (lv == 1).sum(-1)}
        if "rep" in R:
            out["repeated"] = R["rep"][i].sum(-1) / R["tot"][i].sum(-1)
    return out


def holm(p):
    p = np.asarray(p, float)
    adj = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    order, m, run = ok[np.argsort(p[ok])], len(ok), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired correctness; returns (b_only, a_only, p)."""
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    n, k = n10 + n01, min(n10, n01)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)
    return n01, n10, p


def fmt(v, metric):
    return "  n/a" if v is None or np.isnan(v) else f"{v * SCALE[metric]:.2f}"


DISTINCT = "/distinct"  # key suffix of the distinct-check variant of a run


class Data:
    def __init__(self, keys, repeat_keys, distinct_keys=()):
        self.R = {k: run_arrays(k, k in repeat_keys, k in distinct_keys) for k in keys}
        for k in distinct_keys:
            self.R[k + DISTINCT] = distinct_view(self.R[k])
        ids = next(iter(self.R.values()))["ids"]
        for k, R in self.R.items():
            assert np.array_equal(R["ids"], ids), f"{k}: problem set differs"
        n = len(ids)
        # one resample index for every run (and variant), so all comparisons are paired
        self.idx = np.random.default_rng(C.BOOTSTRAP_SEED).integers(0, n, size=(N_BOOT, n))
        self.point = {k: {m: float(v[0]) for m, v in stats(R, np.arange(n)[None, :]).items()}
                      for k, R in self.R.items()}
        self.boot = {}
        for k, R in self.R.items():  # in chunks to keep memory low
            parts = [stats(R, self.idx[j:j + 500]) for j in range(0, N_BOOT, 500)]
            self.boot[k] = {m: np.concatenate([p[m] for p in parts]) for m in parts[0]}

    def ci(self, k, m):
        v = self.boot[k][m]
        v = v[~np.isnan(v)]
        lo, hi = (np.quantile(v, [.025, .975]) if len(v) else (np.nan, np.nan))
        return self.point[k][m], lo, hi, len(v)

    def diff(self, a, b, m):
        """b minus a: point, CI, two-sided p, number of resamples where both are defined."""
        d = self.boot[b][m] - self.boot[a][m]
        d = d[~np.isnan(d)]
        if not len(d):
            return np.nan, np.nan, np.nan, np.nan, 0
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        return (self.point[b][m] - self.point[a][m], *np.quantile(d, [.025, .975]), p, len(d))


def report_diffs(D, comps, metrics, title):
    """comps: list of (label, a, b); prints b - a for each metric, Holm within metric."""
    say(f"\n== {title}")
    say("   difference [95% CI]; p two-sided; holm within metric")
    for m in metrics:
        rows = [(lab, *D.diff(a, b, m)) for lab, a, b in comps]
        adj = holm([r[4] for r in rows])
        for (lab, pt, lo, hi, p, nd), q in zip(rows, adj):
            note = "" if nd == N_BOOT else f"  (defined in {nd}/{N_BOOT})"
            star = "  *" if q < 0.05 else ""
            say(f"  {m:14s} {lab:34s} {fmt(pt, m):>8s} [{fmt(lo, m):>8s}, {fmt(hi, m):>8s}]  "
                f"p={p:.4f} holm={q:.4f}{star}{note}")


def report_mcnemar(D, comps, title):
    say(f"\n== {title}: accuracy, exact McNemar (Holm over the comparisons)")
    rows = [(lab, *mcnemar(D.R[a]["correct"], D.R[b]["correct"])) for lab, a, b in comps]
    for (lab, gain, loss, p), q in zip(rows, holm([r[3] for r in rows])):
        say(f"  {lab:34s} only second correct {gain:3d}, only first correct {loss:3d}  "
            f"p={p:.2g} holm={q:.2g}{'  *' if q < 0.05 else ''}")


def pairwise(ks, suffix=""):
    """Comparisons first minus second over all pairs of ks, as (label, a, b) for b - a."""
    return [(f"{a} - {b}", b + suffix, a + suffix) for a, b in itertools.combinations(ks, 2)]


def main():
    main_keys = list(C.MODELS)
    keys = main_keys + list(C.ABLATION_RUNS) + SAMPLED_SET
    repeat_keys = {k for pair in PAIRS for k in pair}
    D = Data(keys, repeat_keys, distinct_keys=main_keys + SAMPLED_SET)
    say(f"Problem-level paired bootstrap: {N_BOOT} resamples, seed {C.BOOTSTRAP_SEED}, "
        f"{len(D.R[keys[0]]['ids'])} problems shared by all {len(keys)} runs.")

    # 1. Pairwise between models (first minus second, as in the paper)
    sets = (("Main table, models with interpretable rates", MAIN_SET),
            ("Sampled thinking models", SAMPLED_SET))
    for (title, ks), sub in zip(sets, "ab"):
        report_diffs(D, pairwise(ks), ["FRR", "HCR", "score"],
                     f"1{sub}. {title} (first minus second)")

    # 2. Greedy vs sampled
    comps = [(f"{g}: sampled - greedy", g, s) for g, s in PAIRS]
    say("\n== 2. Greedy (main) vs sampled, point estimates")
    for g, s in PAIRS:
        for lab, k in (("greedy", g), ("sampled", s)):
            P = D.point[k]
            say(f"  {g:9s} {lab:7s} acc {100 * P['accuracy']:5.1f}  unfinished "
                f"{round(500 * P['unfinished']):3d}  checks/problem {P['checks/problem']:5.1f}  "
                f"repeated {100 * P['repeated']:4.1f}%  FRR {100 * P['FRR']:5.1f}  "
                f"HCR {100 * P['HCR']:4.1f}  D {100 * P['D']:5.1f}  score {P['score']:.2f}")
    report_diffs(D, comps, ["accuracy", "unfinished", "checks/problem", "repeated",
                            "FRR", "HCR", "D", "score"], "2. Greedy vs sampled (sampled minus greedy)")
    report_mcnemar(D, comps, "2. Greedy vs sampled")

    # 3. Reasoning-effort ablation
    say("\n== 3. Reasoning-effort ablation, point estimates")
    for k in ["gpt5nano"] + [k for k in C.ABLATION_RUNS if k.startswith("gpt")] + \
             ["gemini35flashlite"] + [k for k in C.ABLATION_RUNS if k.startswith("gemini")]:
        P = D.point[k]
        say(f"  {k:34s} acc {100 * P['accuracy']:5.1f}  checks/problem {P['checks/problem']:.3f}  "
            f"median text {P['median text']:7.1f}  median time {P['median time']:5.2f} s  "
            f"HCR {fmt(P['HCR'], 'HCR')}  D {fmt(P['D'], 'D')}")
    report_diffs(D, ABLATION, ["accuracy", "checks/problem", "median text", "median time",
                               "HCR", "D"], "3. Reasoning-effort ablation (second minus first)")
    report_mcnemar(D, ABLATION, "3. Reasoning-effort ablation")

    # 4. Label shares and decisiveness per run
    say("\n== 4. Label shares over decisive checks (all rows) and decisiveness (completed rows), "
        "point [95% CI]")
    for k in main_keys + SAMPLED_SET:
        parts = []
        for m in ("confirmed", "wrong start", "kept", "no fix", "D"):
            pt, lo, hi, _ = D.ci(k, m)
            parts.append(f"{m} {fmt(pt, m)} [{fmt(lo, m)}, {fmt(hi, m)}]")
        say(f"  {k:18s} " + "  ".join(parts))

    # 5. Checks and failure
    say("\n== 5. Checks and failure, point [95% CI]; p one-sided (ratio > 1, difference > 0)")
    for k in main_keys + SAMPLED_SET:
        parts = []
        for m, null in (("check ratio", 1.0), ("level5-level1", 0.0)):
            pt, lo, hi, _ = D.ci(k, m)
            v = D.boot[k][m]
            v = v[~np.isnan(v)]
            p = (v <= null).mean() if len(v) else np.nan
            parts.append(f"{m} {fmt(pt, m)} [{fmt(lo, m)}, {fmt(hi, m)}] p={p:.4f}")
        say(f"  {k:18s} " + "  ".join(parts))

    # 6. FRR below 50%
    say("\n== 6. FRR < 50%, one-sided bootstrap p (Holm over the five main models)")
    rows = []
    for k in MAIN_SET:
        v = D.boot[k]["FRR"]
        v = v[~np.isnan(v)]
        rows.append((k, *D.ci(k, "FRR")[:3], (v >= 0.5).mean()))
    for (k, pt, lo, hi, p), q in zip(rows, holm([r[4] for r in rows])):
        say(f"  {k:18s} FRR {100 * pt:5.1f} [{100 * lo:5.1f}, {100 * hi:5.1f}]  p={p:.4f} "
            f"holm={q:.4f}{'  *' if q < 0.05 else ''}")

    # 7. Distinct checks
    say("\n== 7. Distinct checks (each identical check counted once per response, label of its "
        "first occurrence), completed rows, point [95% CI]")
    say(f"   (n checks, problems); LOW N when n < {C.MIN_N_FOR_RATE} or problems < "
        f"{C.MIN_PROBLEMS_FOR_RATE}; 'all' is the all-checks point estimate")
    for k in main_keys + SAMPLED_SET:
        kd, ln = k + DISTINCT, low_n(D.R[k + DISTINCT])
        parts = []
        for m in ("FRR", "HCR", "D", "score"):
            pt, lo, hi, _ = D.ci(kd, m)
            n, probs, low = ln[m] if m in ln else (None, None, ln["FRR"][2] or ln["HCR"][2])
            size = f" ({n}, {probs})" if n is not None else ""
            flag = " LOW N" if low and m != "D" else ""
            parts.append(f"{m} {fmt(pt, m)} [{fmt(lo, m)}, {fmt(hi, m)}]{size}{flag} "
                         f"all {fmt(D.point[k][m], m)}")
        say(f"  {k:18s} " + "  ".join(parts))
    for (title, ks), sub in zip(sets, "ab"):
        report_diffs(D, pairwise(ks, DISTINCT), ["FRR", "HCR", "score"],
                     f"7{sub}. Distinct checks: {title} (first minus second)")
    say("\n   Significant section-1a pairs under distinct counting:")
    comps = pairwise(MAIN_SET)
    labels = [c[0] for c in comps]
    for m, a, b in (("FRR", "gemma4", "qwen"), ("FRR", "qwen", "deepseek"),
                    ("HCR", "gemma4", "deepseek")):
        lab = f"{a} - {b}"
        q_all, q_dis = (holm([D.diff(x + s, y + s, m)[3] for _, x, y in comps])[labels.index(lab)]
                        for s in ("", DISTINCT))
        pt = D.diff(b + DISTINCT, a + DISTINCT, m)[0]
        verdict = "survives" if q_dis < 0.05 else "does not survive"
        say(f"  {m:5s} {lab:22s} all checks holm={q_all:.4f}; distinct {fmt(pt, m)} "
            f"holm={q_dis:.4f} -> {verdict}")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
