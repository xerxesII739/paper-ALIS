"""
Correct existing results in place, without re-running any model.

  validate   Agreement between a human-labelled workbook (default
             docs/judge_validation_fresh_sample.xlsx) and the labels in results/,
             with bootstrap 95% intervals and a label-share-weighted agreement,
             per-label agreement with the extra rare-label sample, and the
             judge-error correction of FRR and HCR. No judge calls.
  run        Re-judge every recheck of the chosen runs with the current prompt
             and write the labels into the results CSVs (results/ and
             results/ablation_reasoning_effort/).
  regrade    Recompute is_correct in every results CSV with answer_check.py.

Run from the method folder, e.g.:

    python tools/rejudge.py validate
    python tools/rejudge.py run --all          # prints cost/time and asks to confirm
    python tools/rejudge.py regrade
    python summarize.py                        # rebuild tables, CIs and the README block

Checks are rebuilt from each row's saved full_response with find_rechecks(), so
their order matches recheck_labels one-to-one. Identical inputs (same problem and
same before/check/after text, common when a model loops) are judged once and the
label is reused. Checks with an empty BEFORE or AFTER context become inconclusive
without a judge call. Every judged input is appended to a cache file as it
finishes, so an interrupted `run` resumes by running the same command again.

`run` needs ANTHROPIC_API_KEY; `regrade` needs sympy; `validate` needs openpyxl.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
import run_experiment as exp  # noqa: E402

LABELS = [exp.SUCCESSFUL_CORRECTION, exp.HARMFUL_CHANGE, exp.FAILED_CORRECTION,
          exp.CONFIRMED_CORRECT, exp.INCONCLUSIVE]
DEFAULT_CACHE = os.path.join(C.RESULTS_DIR, "judge_cache.jsonl")
DEFAULT_XLSX = os.path.join(C.METHOD_DIR, "docs", "judge_validation_fresh_sample.xlsx")
# Part of the cache key: a hash of the judge prompt template, so editing the prompt
# (or the judge model) never reuses labels judged with the old one.
_PROMPT_HASH = hashlib.sha1(exp.build_judge_prompt(
    "{problem}", "{answer}", {"context_before": "{b}", "sentence": "{c}", "context_after": "{a}"}
).encode("utf-8")).hexdigest()[:12]
# The published labels were cached under "2026-09-30" before the tag was a hash.
PROMPT_TAG = {"1f8273be0c9b": "2026-09-30"}.get(_PROMPT_HASH, _PROMPT_HASH)
_cache_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Cache (resume) and check rebuilding
# ---------------------------------------------------------------------------
def input_key(problem, answer, rc):
    parts = [str(problem), str(answer), rc["context_before"], rc["sentence"],
             rc["context_after"], PROMPT_TAG, C.JUDGE_MODEL]
    if C.JUDGE_TEMPERATURE is not None:  # labels at another temperature are never reused
        parts.append(f"T={C.JUDGE_TEMPERATURE}")
    raw = "\x1f".join(parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def load_cache(path):
    cache = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:  # e.g. the last line of an interrupted run
                    print(f"  [warn] {path}: skipping unreadable line {n}")
                    continue
                cache[rec["key"]] = rec
    return cache


def append_cache(path, rec):
    with _cache_lock:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def rebuild_checks(row):
    rechecks = exp.find_rechecks(str(row["full_response"]))
    raw = row["recheck_labels"]
    labels = json.loads(raw) if isinstance(raw, str) else []
    if len(rechecks) != len(labels):
        raise RuntimeError(f"{row['unique_id']}: {len(rechecks)} rebuilt checks vs "
                           f"{len(labels)} saved labels - find_rechecks changed?")
    return rechecks, labels


def judge_many(jobs, workers, cache_path):
    """jobs: {key: (problem, answer, recheck)} not in the cache. Returns failures."""
    failures = []
    if not jobs:
        return failures
    done, t0, total = 0, time.time(), len(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(exp.judge_recheck, p, a, rc): k for k, (p, a, rc) in jobs.items()}
        for fut in as_completed(futs):
            k = futs[fut]
            try:
                append_cache(cache_path, dict(fut.result(), key=k))
            except Exception as e:  # noqa: BLE001  (not cached -> retried on the next run)
                failures.append((k, repr(e)))
            done += 1
            if done % 50 == 0 or done == total:
                rate = done / max(time.time() - t0, 1e-9)
                eta = (total - done) / rate / 60 if rate else 0
                print(f"  judged {done}/{total}  ({rate:.1f}/s, ~{eta:.0f} min left, "
                      f"{len(failures)} failed)", flush=True)
    return failures


def write_csv_like(df, path):
    """Overwrite path keeping its original line ending, so git shows only real changes."""
    with open(path, "rb") as f:
        crlf = b"\r\n" in f.readline()
    df.to_csv(path, index=False, lineterminator="\r\n" if crlf else "\n")


def _needs_call(rc):
    return bool(rc["context_before"].strip() and rc["context_after"].strip())


def _kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in LABELS)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def _run_paths(keys):
    for key in keys:
        spec = C.resolve_run(key)
        if os.path.exists(spec["output_path"]):
            yield key, spec["output_path"]
        else:
            print(f"[skip] {key}: no results file")


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------
def _stats(pairs, shares):
    """pairs: [(human, judge)]. Returns agreement, kappa, share-weighted agreement."""
    human = [h for h, _ in pairs]
    judge = [j for _, j in pairs]
    po, kappa = _kappa(human, judge)
    weighted = 0.0
    for l in LABELS:
        hits = [h == j for h, j in pairs if j == l]
        if hits:
            weighted += shares.get(l, 0.0) * sum(hits) / len(hits)
    return po, kappa, weighted


_RUN_CACHE = {}  # path -> (dataframe, empty-context inconclusive count per row)


def judged_label_shares(keys):
    """Share of each label among judged rechecks (non-empty context, identical inputs once)."""
    seen, counts = set(), {l: 0 for l in LABELS}
    for _, path in _run_paths(keys):
        df = pd.read_csv(path)
        auto = []  # per row: checks made inconclusive without a judge call (empty context)
        _RUN_CACHE[path] = (df, auto)
        for _, row in df.iterrows():
            rechecks, labels = rebuild_checks(row)
            auto.append(sum(1 for rc, lab in zip(rechecks, labels)
                            if not _needs_call(rc) and lab == exp.INCONCLUSIVE))
            for rc, lab in zip(rechecks, labels):
                if not _needs_call(rc):
                    continue
                k = (row["problem"], rc["context_before"], rc["sentence"], rc["context_after"])
                if k in seen:
                    continue
                seen.add(k)
                counts[lab] = counts.get(lab, 0) + 1
    total = sum(counts.values())
    return {l: c / total for l, c in counts.items()}, total


_Z95 = 1.959963984540054
SHORT = {exp.SUCCESSFUL_CORRECTION: "Fixed", exp.FAILED_CORRECTION: "Missed",
         exp.HARMFUL_CHANGE: "Broke", exp.CONFIRMED_CORRECT: "Confirmed",
         exp.INCONCLUSIVE: "Unclear"}
VALIDATION_OUT = os.path.join(C.RESULTS_DIR, "judge_validation.txt")
FIRST_XLSX = os.path.join(C.METHOD_DIR, "docs", "judge_validation_sample_labelled.xlsx")
# 45 extra checks, 15 per rare judge label (Fixed, Missed, Broke) of the main runs, drawn
# 19 Oct 2026 after the temperature-0 re-judge (seed 1019, one per model-problem pair, no pair
# shared with the two earlier samples) and labelled blind to the judge like the fresh sample.
RARE_XLSX = os.path.join(C.METHOD_DIR, "docs", "judge_validation_rare_labels_labelled.xlsx")


def _wilson(k, n, z=_Z95):
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, centre - half), min(1.0, centre + half)


def _human_label(r):
    return exp.verdicts_to_label(str(r["human_before"]).strip().upper(),
                                 str(r["human_after"]).strip().upper())


def _read_workbook(path):
    df = pd.read_excel(path, sheet_name="Label").merge(pd.read_excel(path, sheet_name="Key"), on="item")
    if df[["human_before", "human_after"]].isna().any().any():
        return None
    return df


def _odd_human_label_column(df):
    """Non-empty values in the workbook's human_label column that are not one of the five labels."""
    if "human_label" not in df.columns:
        return "no human_label column"
    vals = df["human_label"].dropna().astype(str).str.strip()
    vals = vals[vals != ""]
    ok = set(LABELS) | set(SHORT.values())
    odd = sorted(set(vals) - ok)
    if vals.empty:
        return "human_label column is empty; human labels are derived from human_before/human_after"
    return (f"human_label column has values outside the five labels: {odd}" if odd
            else "human_label column values are all among the five labels")


def _strat_boot(pairs, shares, rng, n_boot):
    strata = {l: [p for p in pairs if p[1] == l] for l in LABELS}
    boots = []
    for _ in range(n_boot):
        sample = [x for l in LABELS if strata[l] for x in rng.choices(strata[l], k=len(strata[l]))]
        boots.append(_stats(sample, shares))
    return strata, boots


def _pct_ci(values):
    v = sorted(values)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def _rates_from_totals(T):
    """T: array [..., 5] in LABELS order -> (FRR, HCR); human/judge Unclear is excluded."""
    import numpy as np
    s, h, f, c = (T[..., LABELS.index(l)] for l in (exp.SUCCESSFUL_CORRECTION, exp.HARMFUL_CHANGE,
                                                       exp.FAILED_CORRECTION, exp.CONFIRMED_CORRECT))
    with np.errstate(invalid="ignore", divide="ignore"):
        return f / (s + f), h / (h + c)


def corrected_rates(pairs, n_boot, out, seed=42, source="fresh sample"):
    """
    Judge-label vs misclassification-corrected FRR/HCR for the main runs.
    P(h | j) is estimated from the validation pairs (human h, judge j); for each run
    the judge-label totals N_j over completed problems are mapped to expected human
    totals T_h = sum_j N_j P(h | j). Checks with an empty context are inconclusive
    without a judge call and are kept as Unclear (never reallocated). Bootstrap:
    validation items resampled within each judge-label stratum (shared across runs
    in a replicate) jointly with problems of each run.
    """
    import numpy as np
    sys.path.insert(0, C.METHOD_DIR)
    import bootstrap_ci as BC  # noqa: E402
    K = len(LABELS)
    inc = LABELS.index(exp.INCONCLUSIVE)
    by_j = {j: [LABELS.index(h) for h, jj in pairs if jj == j] for j in LABELS}
    P = np.zeros((K, K))
    for a, j in enumerate(LABELS):
        if by_j[j]:
            P[a] = np.bincount(by_j[j], minlength=K) / len(by_j[j])
        else:
            P[a, a] = 1.0
    rng = np.random.default_rng(seed)
    Pb = np.zeros((n_boot, K, K))
    for a, j in enumerate(LABELS):
        n_j = len(by_j[j])
        if not n_j:
            Pb[:, a, a] = 1.0
            continue
        hj = np.asarray(by_j[j])[rng.integers(0, n_j, size=(n_boot, n_j))]
        for b in range(K):
            Pb[:, a, b] = (hj == b).mean(axis=1)

    def fmt(x, lo, hi):
        return f"{x:6.1%} [{lo:5.1%}, {hi:5.1%}]"

    def q(a):
        a = a[~np.isnan(a)]
        return (float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))) if len(a) else (np.nan, np.nan)

    out(f"\nP(human label | judge label), {source} (rows = judge, columns = human):")
    out("  " + " " * 10 + "".join(f"{SHORT[h]:>10s}" for h in LABELS) + "       n")
    for a, j in enumerate(LABELS):
        out(f"  {SHORT[j]:10s}" + "".join(f"{P[a, b]:10.2f}" for b in range(K)) + f"{len(by_j[j]):8d}")
    out(f"\nBias-corrected FRR and HCR (main runs, completed problems; 95% CI from {n_boot} joint "
        f"bootstrap resamples, seed {seed}):")
    out("  FRR = Missed / (Fixed + Missed); HCR = Broke / (Broke + Confirmed).")
    out(f"  Corrected: expected human totals T_h = sum_j N_j * P(h|j), P from the {source}.")
    out("  Assumptions: one misclassification pattern shared by all models; the human label is the")
    out("  truth; a human Unclear is its own class, so it leaves both numerators and denominators;")
    out("  checks with an empty context (inconclusive without a judge call) stay Unclear.")
    out(f"  {'run':18s} {'judged':>7s}  {'FRR judge':>23s}  {'FRR corrected':>23s}  "
        f"{'HCR judge':>23s}  {'HCR corrected':>23s}")
    pooled_N, pooled_b, rows = np.zeros(K), np.zeros((n_boot, K)), []
    for key in C.MODELS:
        path = C.resolve_run(key)["output_path"]
        if not os.path.exists(path):
            out(f"  {key:18s} no results file")
            continue
        if path not in _RUN_CACHE:
            judged_label_shares([key])
        df, auto = _RUN_CACHE[path]
        auto = np.asarray(auto, dtype=float)
        counts, completed, _ = BC.per_row_arrays(df)
        assert list(BC.LABELS[:K]) == LABELS
        counts = counts[:, :K].astype(float)
        judged = counts.copy()
        judged[:, inc] -= auto
        judged *= completed[:, None]
        N = judged.sum(axis=0)
        frr_j, hcr_j = _rates_from_totals(N)
        ref = BC.stats_from_totals((counts * completed[:, None]).sum(axis=0))
        assert np.isclose(frr_j, ref["frr"]) and np.isclose(hcr_j, ref["hcr"])
        frr_c, hcr_c = _rates_from_totals(N @ P)
        idx = rng.integers(0, len(df), size=(n_boot, len(df)))
        Nb = np.stack([judged[i].sum(axis=0) for i in idx])
        fj_b, hj_b = _rates_from_totals(Nb)
        Tb = np.einsum("bj,bjh->bh", Nb, Pb)
        fc_b, hc_b = _rates_from_totals(Tb)
        pooled_N += N
        pooled_b += Nb
        rows.append((key, frr_j, frr_c, hcr_j, hcr_c))
        out(f"  {key:18s} {int(N.sum()):7d}  {fmt(frr_j, *q(fj_b))}  {fmt(frr_c, *q(fc_b))}  "
            f"{fmt(hcr_j, *q(hj_b))}  {fmt(hcr_c, *q(hc_b))}")
    if rows:
        frr_j, hcr_j = _rates_from_totals(pooled_N)
        frr_c, hcr_c = _rates_from_totals(pooled_N @ P)
        fj_b, hj_b = _rates_from_totals(pooled_b)
        fc_b, hc_b = _rates_from_totals(np.einsum("bj,bjh->bh", pooled_b, Pb))
        out(f"  {'pooled':18s} {int(pooled_N.sum()):7d}  {fmt(frr_j, *q(fj_b))}  {fmt(frr_c, *q(fc_b))}  "
            f"{fmt(hcr_j, *q(hj_b))}  {fmt(hcr_c, *q(hc_b))}")
        up_f = sum(r[2] > r[1] for r in rows)
        up_h = sum(r[4] > r[3] for r in rows)
        out(f"  Direction: corrected FRR {'above' if frr_c > frr_j else 'below'} the judge-label FRR "
            f"pooled ({frr_j:.1%} -> {frr_c:.1%}; higher in {up_f}/{len(rows)} runs); corrected HCR "
            f"{'above' if hcr_c > hcr_j else 'below'} the judge-label HCR pooled ({hcr_j:.1%} -> "
            f"{hcr_c:.1%}; higher in {up_h}/{len(rows)} runs).")
        out("  judged = checks with a judge call on completed problems (empty-context Unclear excluded).")
        out("  The pooled row sums judge-label totals over runs (the same P applies to every run).")


def cmd_validate(args):
    """
    Agreement between the human labels in a validation workbook and the labels
    currently in results/ (no judge calls). 95% intervals from a bootstrap that
    resamples checks within each judge label, as the sample was drawn (seed 42).
    The weighted figure re-weights per-label agreement by how common each label
    is among all judged rechecks of the main runs.
    """
    lab = pd.read_excel(args.xlsx, sheet_name="Label")
    key = pd.read_excel(args.xlsx, sheet_name="Key")
    df = lab.merge(key, on="item")
    if df[["human_before", "human_after"]].isna().any().any():
        sys.exit("Some rows have no human_before/human_after yet - finish labelling first.")
    paths = {os.path.basename(p): p for _, p in _run_paths(C.ALL_RUN_KEYS)}
    frames, pairs, changed = {}, [], 0
    for _, r in df.iterrows():
        # The samples were drawn on 30 Sep 2026, when the main-table GPT-5.4 Nano file was
        # the run later identified as effort=high (run 1); it now sits in the ablation folder.
        name = ("math500_recheck_results_gpt-5.4-nano_effort-high-run1.csv"
                if r["model"] == "gpt-5.4-nano" else f"math500_recheck_results_{r['model']}.csv")
        path = paths[name]
        if path not in frames:
            frames[path] = pd.read_csv(path).set_index("unique_id")
        labels = json.loads(frames[path].loc[r["unique_id"], "recheck_labels"])
        current = labels[int(r["check_idx"])]
        changed += current != r["judge_label"]
        human = exp.verdicts_to_label(str(r["human_before"]).strip().upper(),
                                      str(r["human_after"]).strip().upper())
        pairs.append((human, current))

    shares, n_judged = judged_label_shares(list(C.MODELS))
    po, kappa, weighted = _stats(pairs, shares)
    rng = __import__("random").Random(42)
    strata = {l: [p for p in pairs if p[1] == l] for l in LABELS}
    boots = []
    for _ in range(args.n_boot):
        sample = [x for l in LABELS if strata[l] for x in rng.choices(strata[l], k=len(strata[l]))]
        boots.append(_stats(sample, shares))

    def ci(i):
        v = sorted(b[i] for b in boots)
        return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]

    lines = []

    def out(s=""):
        print(s)
        lines.append(str(s))

    out(f"{os.path.basename(args.xlsx)}: {len(pairs)} checks; labels in results/ that differ "
          f"from the workbook's judge_label: {changed}")
    out(f"Agreement with the human (labels in results/), 95% CI from {args.n_boot} bootstrap resamples:")
    out(f"  agreement          {po:6.1%}   [{ci(0)[0]:.1%}, {ci(0)[1]:.1%}]")
    out(f"  Cohen's kappa      {kappa:6.2f}   [{ci(1)[0]:.2f}, {ci(1)[1]:.2f}]")
    out(f"  weighted agreement {weighted:6.1%}   [{ci(2)[0]:.1%}, {ci(2)[1]:.1%}]"
          f"   (weights: label shares among {n_judged} distinct judged inputs of the main runs)")
    out("\nPer judge label: human agreed / checks   (share among judged rechecks)   [Wilson 95% CI]")
    for l in LABELS:
        g = strata[l]
        if g:
            k_ = sum(h == j for h, j in g)
            lo_, hi_ = _wilson(k_, len(g))
            out(f"  {l:22s} {k_:2d}/{len(g):2d}   ({shares[l]:.1%})   [{lo_:.1%}, {hi_:.1%}]")
    out("\nConfusion (rows = human, columns = judge):")
    out(pd.crosstab(pd.Series([h for h, _ in pairs], name="human"),
                      pd.Series([j for _, j in pairs], name="judge")).to_string())

    # ---- first-prompt sample: labels the first judge prompt gave (workbook judge_label) ----
    first_path = getattr(args, "first_xlsx", FIRST_XLSX)
    first = _read_workbook(first_path) if first_path and os.path.exists(first_path) else None
    first_pairs, first_boots = None, None
    if first is not None and os.path.abspath(first_path) != os.path.abspath(args.xlsx):
        first_pairs = [(_human_label(r), r["judge_label"]) for _, r in first.iterrows()]
        f_po, f_kappa, f_w = _stats(first_pairs, shares)
        # Same seed-42 stream, continued after the fresh-sample resamples (so the two
        # samples are resampled independently and the numbers above are unchanged).
        f_strata, first_boots = _strat_boot(first_pairs, shares, rng, args.n_boot)

        def fci(i):
            return _pct_ci([b[i] for b in first_boots])

        out(f"\nFirst-prompt sample {os.path.basename(first_path)}: {len(first_pairs)} checks, "
            f"human labels vs the first prompt's judge_label (workbook), 95% CI from {args.n_boot} "
            f"stratified bootstrap resamples:")
        out(f"  agreement          {f_po:6.1%}   [{fci(0)[0]:.1%}, {fci(0)[1]:.1%}]")
        out(f"  Cohen's kappa      {f_kappa:6.2f}   [{fci(1)[0]:.2f}, {fci(1)[1]:.2f}]")
        out(f"  weighted agreement {f_w:6.1%}   [{fci(2)[0]:.1%}, {fci(2)[1]:.1%}]")
        d_lo, d_hi = _pct_ci([a[1] - b[1] for a, b in zip(boots, first_boots)])
        out(f"  kappa difference (fresh - first) {kappa - f_kappa:+.2f}   [{d_lo:+.2f}, {d_hi:+.2f}]"
            f"   (independent samples, each resampled within judge label)")
        d_lo, d_hi = _pct_ci([a[0] - b[0] for a, b in zip(boots, first_boots)])
        out(f"  agreement difference (fresh - first) {po - f_po:+.1%}   [{d_lo:+.1%}, {d_hi:+.1%}]")
        out("\n  Per judge label (first prompt): human agreed / checks   [Wilson 95% CI]")
        for l in LABELS:
            g = f_strata[l]
            if g:
                k_ = sum(h == j for h, j in g)
                lo_, hi_ = _wilson(k_, len(g))
                out(f"  {l:22s} {k_:2d}/{len(g):2d}   [{lo_:.1%}, {hi_:.1%}]")
    else:
        out(f"\n(first-prompt sample not found or not fully labelled: {first_path})")

    corrected_rates(pairs, args.n_boot, out, seed=42)

    # ---- extra rare-label checks: more than 12 human labels per rare judge label ----
    rare_path = getattr(args, "rare_xlsx", RARE_XLSX)
    rare = _read_workbook(rare_path) if rare_path and os.path.exists(rare_path) else None
    rare_pairs = None
    if rare is not None:
        main_path = {os.path.basename(C.resolve_run(k)["output_path"]): C.resolve_run(k)["output_path"]
                     for k in C.MODELS}
        rare_pairs, r_changed = [], 0
        for _, r in rare.iterrows():  # drawn from the main runs, after the temperature-0 re-judge
            path = main_path[f"math500_recheck_results_{r['model']}.csv"]
            if path not in frames:
                frames[path] = pd.read_csv(path).set_index("unique_id")
            current = json.loads(frames[path].loc[r["unique_id"], "recheck_labels"])[int(r["check_idx"])]
            r_changed += current != r["judge_label"]
            rare_pairs.append((_human_label(r), current))
        both = pairs + rare_pairs
        out(f"\nRare-label sample {os.path.basename(rare_path)}: {len(rare_pairs)} checks; labels in "
            f"results/ that differ from the workbook's judge_label: {r_changed}")
        out("  Per judge label: human agreed / checks, rare-label sample | fresh + rare-label  [Wilson 95% CI]")
        for l in LABELS:
            g = [p for p in rare_pairs if p[1] == l]
            if g:
                k_ = sum(h == j for h, j in g)
                gb = [p for p in both if p[1] == l]
                kb = sum(h == j for h, j in gb)
                lo_, hi_ = _wilson(kb, len(gb))
                out(f"  {l:22s} {k_:2d}/{len(g):2d} | {kb:2d}/{len(gb):2d} = {kb / len(gb):5.1%}   "
                    f"[{lo_:.1%}, {hi_:.1%}]")
        out("  Confusion, rare-label sample (rows = human, columns = judge):")
        out(pd.crosstab(pd.Series([h for h, _ in rare_pairs], name="human"),
                        pd.Series([j for _, j in rare_pairs], name="judge")).to_string())
        out("\nCorrection with the fresh and rare-label samples together (P from both, same assumptions):")
        corrected_rates(both, args.n_boot, out, seed=42, source="fresh + rare-label samples")
    else:
        out(f"\n(rare-label sample not found or not fully labelled: {rare_path})")

    out("\nHuman label column check:")
    out(f"  {os.path.basename(args.xlsx)}: {_odd_human_label_column(df)}")
    if first is not None and first_pairs is not None:
        out(f"  {os.path.basename(first_path)}: {_odd_human_label_column(first)}")

    header = [
        "Judge validation (python tools/rejudge.py validate; no judge calls)",
        f"Compared: human labels (one rater, blind to the judge label, sees the gold answer; "
        f"label derived from human_before/human_after) vs judge labels.",
        f"Fresh sample: {os.path.relpath(args.xlsx, C.METHOD_DIR)}, {len(pairs)} checks "
        f"({', '.join(f'{SHORT[l]} {len(strata[l])}' for l in LABELS)} by judge label); judge labels = "
        f"current labels in results/ (GPT-5.4 Nano from ..._effort-high-run1.csv, the file the sample was drawn from).",
        (f"First-prompt sample: {os.path.relpath(first_path, C.METHOD_DIR)}, {len(first_pairs)} checks; "
         f"judge labels = the workbook's judge_label (first judge prompt); used to revise the prompt."
         if first_pairs is not None else "First-prompt sample: not available."),
        (f"Rare-label sample: {os.path.relpath(rare_path, C.METHOD_DIR)}, {len(rare_pairs)} checks "
         f"(15 per rare judge label of the main runs); used for per-label agreement and the correction."
         if rare_pairs is not None else "Rare-label sample: not available."),
        f"Label-share weights: {n_judged} distinct judged inputs of the main runs ({', '.join(C.MODELS)}).",
        f"Bootstrap: {args.n_boot} resamples, seed 42, stratified by judge label (12 per label).",
        "Labels: successful_correction=Fixed, failed_correction=Missed, harmful_change=Broke, "
        "confirmed_correct=Confirmed, inconclusive=Unclear.",
        "=" * 100, "",
    ]
    os.makedirs(os.path.dirname(VALIDATION_OUT), exist_ok=True)
    with open(VALIDATION_OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(header + lines) + "\n")
    print(f"\nwrote {os.path.relpath(VALIDATION_OUT, C.METHOD_DIR)}")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def cmd_run(args):
    keys = C.ALL_RUN_KEYS if args.all else args.only
    if not keys:
        sys.exit("Choose runs with --all or --only KEY [KEY ...]")
    cache = load_cache(args.cache)
    plan, jobs = [], {}
    for key, path in _run_paths(keys):
        df = pd.read_csv(path)
        per_row, n, n_empty = [], 0, 0
        for _, row in df.iterrows():
            rechecks, _ = rebuild_checks(row)
            ks = []
            for rc in rechecks:
                k = input_key(row["problem"], row["ground_truth_answer"], rc)
                ks.append(k)
                n += 1
                n_empty += not _needs_call(rc)
                if k not in cache:
                    jobs.setdefault(k, (row["problem"], row["ground_truth_answer"], rc))
            per_row.append(ks)
        plan.append((key, path, df, per_row, n, n_empty))

    n_calls = sum(_needs_call(rc) for _, _, rc in jobs.values())
    print(f"{'run':38s} {'checks':>7s} {'empty ctx':>9s}")
    for key, _, _, _, n, e in plan:
        print(f"{key:38s} {n:7d} {e:9d}")
    print(f"\nTotal checks {sum(p[4] for p in plan)}; not in the cache: {len(jobs)} unique, "
          f"of which {n_calls} need a judge call.")
    if n_calls:
        print(f"Estimated cost ~${n_calls * C.JUDGE_COST_PER_CALL_USD:.0f}; time "
              f"~{n_calls * 3.2 / args.workers / 3600:.1f} h at {args.workers} workers (rough).")
        if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
            sys.exit("Stopped. Nothing was judged or written.")
    failures = judge_many(jobs, args.workers, args.cache)
    if failures:
        sys.exit(f"\n{len(failures)} judge calls failed and were not cached (first: "
                 f"{failures[0][1]}). Nothing was written; run the same command again.")

    cache = load_cache(args.cache)
    used = {k for _, _, _, per_row, _, _ in plan for ks in per_row for k in ks}
    unparsed = sum(1 for k in used if cache[k].get("note", "").startswith("unparsed"))
    if unparsed:
        print(f"[note] {unparsed} judge replies could not be parsed and count as inconclusive "
              f"(note 'unparsed' in {args.cache}).")
    for key, path, df, per_row, _, _ in plan:
        for idx, ks in zip(df.index, per_row):
            labels = [cache[k]["label"] for k in ks]
            cnt = {l: labels.count(l) for l in LABELS}
            df.at[idx, "recheck_labels"] = json.dumps(labels)
            df.at[idx, "num_successful_correction"] = cnt[exp.SUCCESSFUL_CORRECTION]
            df.at[idx, "num_harmful_change"] = cnt[exp.HARMFUL_CHANGE]
            df.at[idx, "num_failed_correction"] = cnt[exp.FAILED_CORRECTION]
            df.at[idx, "num_confirmed_correct"] = cnt[exp.CONFIRMED_CORRECT]
            df.at[idx, "num_inconclusive"] = cnt[exp.INCONCLUSIVE]
            df.at[idx, "num_not_classified"] = 0
            df.at[idx, "num_corrective"] = cnt[exp.SUCCESSFUL_CORRECTION]
            df.at[idx, "num_confirmatory"] = (cnt[exp.HARMFUL_CHANGE] + cnt[exp.FAILED_CORRECTION]
                                              + cnt[exp.CONFIRMED_CORRECT])
        write_csv_like(df, path)
        print(f"updated {os.path.relpath(path, C.METHOD_DIR)}")
    print("\nNext: python tools/rejudge.py regrade, then python summarize.py")


# ---------------------------------------------------------------------------
# regrade
# ---------------------------------------------------------------------------
def cmd_regrade(args):
    import answer_check
    if not answer_check._SYMPY_AVAILABLE:
        sys.exit("sympy is not installed here (pip install sympy): regrading without it "
                 "would give different answers than on a machine that has it.")
    total = 0
    for key, path in _run_paths(C.ALL_RUN_KEYS):
        df = pd.read_csv(path)
        changed = []
        for idx, row in df.iterrows():
            ans = row["model_final_answer"]
            new = answer_check.answers_match(ans, row["ground_truth_answer"]) if pd.notna(ans) else None
            old = row["is_correct"]
            old = None if pd.isna(old) else bool(old)
            if new != old:
                changed.append((row["unique_id"], old, new, row["ground_truth_answer"], ans))
                df.at[idx, "is_correct"] = new
        acc = (df["is_correct"].astype(str) == "True").mean()
        print(f"{key:38s} {len(changed):3d} changed, accuracy now {acc:.1%}")
        for uid, o, n, gt, ans in changed:
            print(f"    {o} -> {n}  {uid}: truth {gt!s:30.30s} answer {str(ans)[:60]}")
        if changed and not args.dry_run:
            write_csv_like(df, path)
        total += len(changed)
    print(f"\n{total} rows changed" + (" (dry run, nothing written)" if args.dry_run else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="agreement of the labels in results/ with human labels")
    v.add_argument("--xlsx", default=DEFAULT_XLSX)
    v.add_argument("--n-boot", type=int, default=5000)
    v.add_argument("--first-xlsx", default=FIRST_XLSX,
                   help="first-prompt labelled sample (judge labels from its own judge_label column)")
    v.add_argument("--rare-xlsx", default=RARE_XLSX,
                   help="extra rare-label sample (Fixed, Missed, Broke; main runs)")
    r = sub.add_parser("run", help="re-judge runs and write labels into the results CSVs")
    r.add_argument("--all", action="store_true")
    r.add_argument("--only", nargs="+", choices=C.ALL_RUN_KEYS)
    r.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    r.add_argument("--workers", type=int, default=C.MAX_PARALLEL_CLASSIFY_WORKERS)
    r.add_argument("--cache", default=DEFAULT_CACHE, help="judge cache file (resume)")
    g = sub.add_parser("regrade", help="recompute is_correct with answer_check.py")
    g.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    {"validate": cmd_validate, "run": cmd_run, "regrade": cmd_regrade}[args.cmd](args)


if __name__ == "__main__":
    main()
