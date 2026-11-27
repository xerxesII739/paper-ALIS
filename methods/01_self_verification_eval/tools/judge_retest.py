"""
Test-retest reliability of the judge: judge a sample of already-judged inputs a
second time with the same prompt and settings, and compare with the labels in
results/. Raw judge replies are saved, so malformed replies can be counted.

Sample: distinct judged inputs of the seven main runs (non-empty context,
identical inputs once), stratified by current label, PER_LABEL per label
(seed 42). Agreement is reported unweighted and re-weighted by how common each
label is among all judged inputs. Intervals: 5,000 bootstrap resamples (seed
42) of problems (run, problem), since several inputs can come from one problem.
The summary is printed and written to results/judge_retest_summary.txt.

Run from the method folder:
    python tools/judge_retest.py            # asks before calling the judge
    python tools/judge_retest.py --report   # no API calls: report saved replies only
Calling the judge needs ANTHROPIC_API_KEY and the anthropic package.
Interrupted runs resume: replies already in results/judge_retest.jsonl are reused.
"""
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import run_experiment as exp  # noqa: E402
import rejudge as RJ  # noqa: E402

PER_LABEL = 100
WORKERS = 8
OUT = os.path.join(C.RESULTS_DIR, "judge_retest.jsonl")
SUMMARY = os.path.join(C.RESULTS_DIR, "judge_retest_summary.txt")
N_BOOT = 5000
LABELS = RJ.LABELS


def collect_inputs():
    seen, items = set(), []
    for key in C.MODELS:
        df = pd.read_csv(C.resolve_run(key)["output_path"])
        for _, row in df.iterrows():
            rechecks, labels = RJ.rebuild_checks(row)
            for rc, lab in zip(rechecks, labels):
                if not RJ._needs_call(rc):
                    continue
                k = RJ.input_key(row["problem"], row["ground_truth_answer"], rc)
                if k in seen:
                    continue
                seen.add(k)
                items.append({"key": k, "run": key, "unique_id": row["unique_id"],
                              "problem": row["problem"], "answer": row["ground_truth_answer"],
                              "rc": rc, "label_1": lab})
    return items


def judge_once(it):
    prompt = exp.build_judge_prompt(it["problem"], it["answer"], it["rc"])
    text, stop = exp.call_judge(prompt)
    before, after, _, _ = exp.parse_judge_reply(text)
    return {"key": it["key"], "run": it["run"], "unique_id": it["unique_id"],
            "label_1": it["label_1"], "label_2": exp.verdicts_to_label(before, after),
            "parsed": bool(before and after), "stop_reason": stop, "raw_reply": text,
            "temperature": C.JUDGE_TEMPERATURE}


def retest_stats(a, b, shares):
    """a, b: int label arrays (first, second judging). Returns the reported statistics."""
    L = len(LABELS)
    same = a == b
    po = same.mean()
    pa, pb = np.bincount(a, minlength=L) / len(a), np.bincount(b, minlength=L) / len(b)
    pe = (pa * pb).sum()
    # re-weight every input by (share among all judged inputs) / (share in this sample)
    w = np.array([shares[LABELS[j]] for j in range(L)]) / np.where(pa > 0, pa, np.nan)
    wi = w[a]
    W = wi.sum()
    pw = np.bincount(a, weights=wi, minlength=L) / W
    qw = np.bincount(b, weights=wi, minlength=L) / W
    po_w = (wi * same).sum() / W
    pe_w = (pw * qw).sum()
    out = {"agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else np.nan,
           "weighted agreement": po_w,
           "weighted kappa": (po_w - pe_w) / (1 - pe_w) if pe_w < 1 else np.nan}
    for j, lab in enumerate(LABELS):
        m = a == j
        out[f"same: {lab}"] = same[m].mean() if m.any() else np.nan
    return out


def report(res, shares):
    a = np.array([LABELS.index(r["label_1"]) for r in res])
    b = np.array([LABELS.index(r["label_2"]) for r in res])
    point = retest_stats(a, b, shares)
    clusters = {}
    for i, r in enumerate(res):
        clusters.setdefault((r["run"], r["unique_id"]), []).append(i)
    members = list(clusters.values())
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    boot = {k: [] for k in point}
    for _ in range(N_BOOT):
        ix = np.concatenate([members[c] for c in rng.integers(0, len(members), len(members))])
        for k, v in retest_stats(a[ix], b[ix], shares).items():
            boot[k].append(v)
    ci = {k: np.nanquantile(np.array(v, float), [.025, .975]) for k, v in boot.items()}
    unparsed = sum(not r["parsed"] for r in res)
    L = [f"Judge test-retest on {len(res)} inputs from {len(members)} problems "
         f"(same prompt and settings, judge temperature {C.JUDGE_TEMPERATURE}; "
         f"{N_BOOT} problem-level bootstrap resamples, "
         f"seed {C.BOOTSTRAP_SEED}).",
         f"  unparsed replies: {unparsed} of {len(res)}"]
    for k in ("agreement", "kappa", "weighted agreement", "weighted kappa"):
        pct = "kappa" not in k
        f = (lambda v: f"{100 * v:5.1f}%") if pct else (lambda v: f"{v:5.2f}")
        L.append(f"  {k:22s} {f(point[k])}  [{f(ci[k][0])}, {f(ci[k][1])}]")
    L.append("  weighted = re-weighted by each label's share among all judged inputs")
    for lab in LABELS:
        k = f"same: {lab}"
        n = int((a == LABELS.index(lab)).sum())
        if n:
            L.append(f"  same label, {lab:22s} {round(point[k] * n):3d}/{n:3d} = "
                     f"{100 * point[k]:5.1f}% [{100 * ci[k][0]:5.1f}, {100 * ci[k][1]:5.1f}]   "
                     f"(share among judged inputs {shares[lab]:.1%})")
    flips = {}
    for x, y in zip(a, b):
        if x != y:
            flips[(LABELS[x], LABELS[y])] = flips.get((LABELS[x], LABELS[y]), 0) + 1
    L.append("  most common changes (first -> second):")
    for (x, y), n in sorted(flips.items(), key=lambda t: -t[1])[:8]:
        L.append(f"    {x} -> {y}: {n}")
    text = "\n".join(L)
    print("\n" + text)
    with open(SUMMARY, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nWritten to {SUMMARY}")


def main():
    items = collect_inputs()
    shares = {l: sum(it["label_1"] == l for it in items) / len(items) for l in LABELS}
    rng = random.Random(42)
    sample = []
    for l in LABELS:
        pool = [it for it in items if it["label_1"] == l]
        sample += rng.sample(pool, min(PER_LABEL, len(pool)))
    done = {}
    wanted = {it["key"] for it in sample}
    if os.path.exists(OUT):
        lines = [l for l in open(OUT, encoding="utf-8") if l.strip()]
        for line in lines:
            r = json.loads(line)
            if r["key"] in wanted:
                done[r["key"]] = r
        if len(done) < len(lines):  # replies for another sample or judge setting
            with open(OUT, "w", encoding="utf-8") as f:
                for r in done.values():
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  dropped {len(lines) - len(done)} saved replies from another "
                  f"sample or judge setting")
    todo = [it for it in sample if it["key"] not in done]
    print(f"{len(items)} distinct judged inputs; sample {len(sample)} "
          f"({PER_LABEL} per label); still to judge: {len(todo)}")
    if todo and "--report" in sys.argv:
        print("  --report: not calling the judge; reporting the saved replies only")
    elif todo:
        if input(f"Call {C.JUDGE_MODEL} {len(todo)} times (about USD "
                 f"{0.0025 * len(todo):.2f})? [y/N] ").strip().lower() != "y":
            return
        with ThreadPoolExecutor(max_workers=WORKERS) as pool, open(OUT, "a", encoding="utf-8") as f:
            futs = [pool.submit(judge_once, it) for it in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    r = fut.result()
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    done[r["key"]] = r
                except Exception as e:  # noqa: BLE001  (not saved -> retried next time)
                    print("  failed:", repr(e)[:120])
                if i % 50 == 0:
                    print(f"  judged {i}/{len(todo)}", flush=True)
    res = [done[it["key"]] for it in sample if it["key"] in done]
    if res:
        report(res, shares)


if __name__ == "__main__":
    main()
