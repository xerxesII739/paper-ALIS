"""
Context-window ablation of the judge: how much does the 3-sentence context on each
side of a check drive the labels (in particular Unclear, i.e. decisiveness)?

Sample: distinct judged inputs of the seven main runs (non-empty context, identical
inputs once), stratified by their current label, PER_LABEL per label (seed 42).
For each sampled check the context is rebuilt with 1 and 5 sentences per side, using
the same rule as run_experiment.find_rechecks (stop at a neighbouring check), and judged
again with the current judge settings (config.JUDGE_TEMPERATURE). The 3-sentence label is
the one already in results/. A side that becomes empty is Unclear without a call, as in
the pipeline. Shares are reported unweighted and re-weighted by each label's share among
all judged inputs. Raw replies are saved; interrupted runs resume.

Part 2 (--full rare | --full all): re-judge the main runs with a five-sentence window and
repeat the per-model rates and the pairwise tests of tools/paired_tests.py on the new
labels. "rare" re-judges every distinct input now labelled Fixed, Missed or Broke and keeps
the other labels; "all" re-judges every distinct input. Inputs are identified by their
five-sentence context, and replies already saved (sample above) are reused.

Run from the method folder:
    python tools/context_window_ablation.py                 # sample; asks before calling the judge
    python tools/context_window_ablation.py --full rare     # sample + rare labels at five sentences
    python tools/context_window_ablation.py --full all      # sample + every check at five sentences
    add --report to any of these for no API calls (report saved replies only)
Output: results/context_window_ablation.jsonl (replies), results/context_window_ablation.txt
"""
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import run_experiment as exp  # noqa: E402
import rejudge as RJ  # noqa: E402
import paired_tests as PT  # noqa: E402
from bootstrap_ci import per_row_arrays  # noqa: E402

WINDOWS = (1, 3, 5)
PER_LABEL = 40
WORKERS = 8
SEED = 42
OUT = os.path.join(C.RESULTS_DIR, "context_window_ablation.jsonl")
SUMMARY = os.path.join(C.RESULTS_DIR, "context_window_ablation.txt")
LABELS = RJ.LABELS
SHORT = {exp.SUCCESSFUL_CORRECTION: "Fixed", exp.FAILED_CORRECTION: "Missed",
         exp.HARMFUL_CHANGE: "Broke", exp.CONFIRMED_CORRECT: "Confirmed", exp.INCONCLUSIVE: "Unclear"}


def checks_with_window(text, k):
    """run_experiment.find_rechecks with k sentences of context per side (k=3 is the pipeline)."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    idx = [i for i, s in enumerate(sentences)
           if exp.RECHECK_REGEX.search(s) and not exp.EXCLUDE_REGEX.search(s)]
    out = []
    for pos, i in enumerate(idx):
        prev_recheck = idx[pos - 1] if pos > 0 else -1
        next_recheck = idx[pos + 1] if pos + 1 < len(idx) else len(sentences)
        before_start = max(0, i - k, prev_recheck + 1)
        after_end = min(len(sentences), i + k + 1, next_recheck)
        out.append({"sentence": sentences[i].strip(),
                    "context_before": " ".join(sentences[before_start:i]).strip(),
                    "context_after": " ".join(sentences[i + 1:after_end]).strip()})
    return out


def collect():
    seen, items = set(), []
    for key in C.MODELS:
        df = pd.read_csv(C.resolve_run(key)["output_path"])
        for _, row in df.iterrows():
            rechecks, labels = RJ.rebuild_checks(row)
            if not rechecks:
                continue
            text = str(row["full_response"])
            assert checks_with_window(text, 3) == rechecks, "window-3 rebuild differs from find_rechecks"
            for j, (rc, lab) in enumerate(zip(rechecks, labels)):
                if not RJ._needs_call(rc):
                    continue
                k3 = RJ.input_key(row["problem"], row["ground_truth_answer"], rc)
                if k3 in seen:
                    continue
                seen.add(k3)
                items.append({"key": k3, "run": key, "unique_id": row["unique_id"], "check_idx": j,
                              "problem": row["problem"], "answer": row["ground_truth_answer"],
                              "text": text, "label_3": lab})
    return items


def judge_one(it, k):
    rc = checks_with_window(it["text"], k)[it["check_idx"]]
    r = exp.judge_recheck(it["problem"], it["answer"], rc)
    return {"key": it["key"], "window": k, "run": it["run"], "unique_id": it["unique_id"],
            "check_idx": it["check_idx"], "label_3": it["label_3"], "label": r["label"],
            "called": r["called"], "note": r["note"], "raw_reply": r.get("raw_reply"),
            "temperature": C.JUDGE_TEMPERATURE}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in LABELS)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def report(sample, done, shares):
    rows = []
    for it in sample:
        rec = {3: it["label_3"]}
        for k in (1, 5):
            r = done.get((it["key"], k))
            if r is None:
                break
            rec[k] = r["label"]
        else:
            rows.append((it["label_3"], rec))
    if not rows:
        print("No complete items yet.")
        return ""
    n = len(rows)
    samp = {lab: sum(1 for l3, _ in rows if l3 == lab) / n for lab in LABELS}
    w = np.array([shares[l3] / samp[l3] for l3, _ in rows])
    L = [f"Context-window ablation on {n} distinct judged inputs of the main runs "
         f"({PER_LABEL} per current label, seed {SEED}; judge temperature {C.JUDGE_TEMPERATURE}).",
         "  weighted = re-weighted by each label's share among all judged inputs",
         f"  {'window':8s} " + " ".join(f"{SHORT[l]:>9s}" for l in LABELS) + "   Unclear(w)  decisive(w)  same as 3 (w)  kappa vs 3"]
    for k in WINDOWS:
        labs = [rec[k] for _, rec in rows]
        counts = " ".join(f"{labs.count(l):9d}" for l in LABELS)
        unc = np.array([l == exp.INCONCLUSIVE for l in labs])
        same = np.array([rec[k] == rec[3] for _, rec in rows])
        uw = (w * unc).sum() / w.sum()
        sw = (w * same).sum() / w.sum()
        _, kap = kappa(labs, [rec[3] for _, rec in rows])
        L.append(f"  {k:<8d} {counts}   {100 * uw:9.1f}%  {100 * (1 - uw):10.1f}%  {100 * sw:12.1f}%  {kap:9.2f}")
    L.append("  per current (3-sentence) label, share that keeps its label at 1 / 5 sentences:")
    for lab in LABELS:
        sub = [rec for l3, rec in rows if l3 == lab]
        if sub:
            k1 = sum(r[1] == lab for r in sub) / len(sub)
            k5 = sum(r[5] == lab for r in sub) / len(sub)
            L.append(f"    {SHORT[lab]:10s} n={len(sub):3d}   1 sentence {100 * k1:5.1f}%   5 sentences {100 * k5:5.1f}%")
    calls = sum(1 for r in done.values() if r["called"])
    unparsed = sum(1 for r in done.values() if str(r["note"]).startswith("unparsed"))
    L.append(f"  judge calls: {calls}; unparsed replies: {unparsed}")
    text = "\n".join(L)
    print("\n" + text)
    return text


def judge_parallel(jobs, out_path, done_fn):
    """jobs: list of (record_stub, problem, answer, rc). Saves each reply; returns failures."""
    failures = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool, open(out_path, "a", encoding="utf-8") as f:
        futs = {pool.submit(exp.judge_recheck, p, a, rc): stub for stub, p, a, rc in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            stub = futs[fut]
            try:
                r = fut.result()
                rec = dict(stub, label=r["label"], called=r["called"], note=r["note"],
                           raw_reply=r.get("raw_reply"), temperature=C.JUDGE_TEMPERATURE)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done_fn(rec)
            except Exception as e:  # noqa: BLE001  (not saved -> retried next time)
                failures += 1
                print("  failed:", repr(e)[:120])
            if i % 100 == 0 or i == len(jobs):
                print(f"  judged {i}/{len(jobs)}", flush=True)
    return failures


RARE = {exp.SUCCESSFUL_CORRECTION, exp.FAILED_CORRECTION, exp.HARMFUL_CHANGE}
W5 = "/w5"  # key suffix of a run with five-sentence labels


def full_window5(mode, records, ask):
    """Re-judge the main runs at five sentences (mode rare|all) and test the comparisons."""
    covered = RARE if mode == "rare" else set(LABELS)
    occ, dfs = [], {}
    for key in C.MODELS:
        df = pd.read_csv(C.resolve_run(key)["output_path"]).sort_values("unique_id").reset_index(drop=True)
        dfs[key] = df
        for r, row in df.iterrows():
            rechecks, labels = RJ.rebuild_checks(row)
            if not rechecks:
                continue
            w5 = checks_with_window(str(row["full_response"]), 5)
            for j, (rc, lab) in enumerate(zip(rechecks, labels)):
                if not RJ._needs_call(rc):
                    continue
                key5 = RJ.input_key(row["problem"], row["ground_truth_answer"], w5[j])
                occ.append({"run": key, "row": r, "unique_id": row["unique_id"], "check_idx": j,
                            "label_3": lab, "key5": key5, "problem": row["problem"],
                            "answer": row["ground_truth_answer"], "rc5": w5[j]})
    where = {(o["run"], o["unique_id"], o["check_idx"]): o["key5"] for o in occ}
    done5 = {}
    for r in records:  # replies saved by the sample (keyed there by the 3-sentence input)
        if r["window"] == 5:
            k5 = r.get("key5") or where.get((r["run"], r["unique_id"], r["check_idx"]))
            if k5:
                done5[k5] = r["label"]
    need = [o for o in occ if o["label_3"] in covered]
    todo, seen = [], set()
    for o in need:
        if o["key5"] not in done5 and o["key5"] not in seen:
            seen.add(o["key5"])
            todo.append(o)
    print(f"\nFive-sentence re-judge ({mode}): {len(need)} checks in the main runs, "
          f"{len({o['key5'] for o in need})} distinct inputs, still to judge: {len(todo)}")
    if todo and ask:
        if input(f"Call {C.JUDGE_MODEL} about {len(todo)} times (about USD "
                 f"{C.JUDGE_COST_PER_CALL_USD * len(todo):.2f})? [y/N] ").strip().lower() == "y":
            jobs = [({"window": 5, "key5": o["key5"], "run": o["run"], "unique_id": o["unique_id"],
                      "check_idx": o["check_idx"], "label_3": o["label_3"]},
                     o["problem"], o["answer"], o["rc5"]) for o in todo]
            judge_parallel(jobs, OUT, lambda rec: done5.__setitem__(rec["key5"], rec["label"]))
    missing = sum(1 for o in need if o["key5"] not in done5)
    if missing:
        print(f"{missing} of {len(need)} checks not judged yet; run again to finish.")
        return ""

    # five-sentence label lists: covered labels replaced, the rest kept
    new = {k: [json.loads(x) if isinstance(x, str) else x for x in df["recheck_labels"]]
           for k, df in dfs.items()}
    for o in need:
        new[o["run"]][o["row"]][o["check_idx"]] = done5[o["key5"]]

    def run_arrays(key, with_repeats=False, with_distinct=False):
        base = key[:-len(W5)] if key.endswith(W5) else key
        df = dfs[base].copy()
        if key.endswith(W5):
            df["recheck_labels"] = [json.dumps(v) if isinstance(v, list) else v for v in new[base]]
        counts, completed, correct = per_row_arrays(df)
        return {"ids": df["unique_id"].to_numpy(), "counts": counts, "completed": completed,
                "correct": correct, "comp": counts * completed[:, None],
                "checks": df["num_rechecks"].fillna(0).to_numpy(float),
                "time": df["response_time_sec"].to_numpy(float),
                "text": df["full_response"].fillna("").astype(str).str.len().to_numpy(float),
                "level": df["level"].to_numpy()}

    PT.run_arrays = run_arrays
    PT.LINES.clear()
    keys = list(C.MODELS)
    D = PT.Data(keys + [k + W5 for k in keys], set())
    changed = sum(1 for o in need if done5[o["key5"]] != o["label_3"])
    PT.say(f"\nFive-sentence window, main runs ({mode}: "
           + ("Fixed, Missed and Broke re-judged, other labels kept" if mode == "rare"
              else "every check re-judged") + f"; {len(need)} checks, {changed} changed label).")
    PT.say(f"  paired problem-level bootstrap as in paired_tests.py ({PT.N_BOOT} resamples, seed "
           f"{C.BOOTSTRAP_SEED}); low = fewer than {C.MIN_N_FOR_RATE} checks or "
           f"{C.MIN_PROBLEMS_FOR_RATE} problems")
    if mode == "rare":
        PT.say("  Confirmed and Unclear labels are kept from the three-sentence run, so checks that would move")
        PT.say("  from them to another label are missed: decisiveness is not reported, and the five-sentence")
        PT.say("  FRR, HCR and score are indicative.")
    metrics = ("FRR", "HCR", "score") if mode == "rare" else ("FRR", "HCR", "D", "score")
    for m in metrics:
        PT.say(f"  {m}")
        for k in keys:
            cells = []
            for kk in (k, k + W5):
                pt, lo, hi, _ = D.ci(kk, m)
                ln = PT.low_n(D.R[kk])
                flag = " low" if (m in ln and ln[m][2]) or (m == "score" and (ln["FRR"][2] or ln["HCR"][2])) else ""
                cells.append(f"{PT.fmt(pt, m):>7s} [{PT.fmt(lo, m):>7s}, {PT.fmt(hi, m):>7s}]{flag:4s}")
            PT.say(f"    {k:20s} 3 sentences {cells[0]}   5 sentences {cells[1]}")
    for m in ("FRR", "HCR", "score"):
        for w in ("", W5):
            order = sorted(PT.MAIN_SET, key=lambda k: D.point[k + w][m])
            PT.say(f"  order by {m} ({'5' if w else '3'} sentences, low to high): " + ", ".join(order))
    PT.report_diffs(D, PT.pairwise(PT.MAIN_SET), ["FRR", "HCR", "score"], "main models, 3 sentences")
    PT.report_diffs(D, PT.pairwise(PT.MAIN_SET, W5), ["FRR", "HCR", "score"], "main models, 5 sentences")
    PT.report_diffs(D, [(k, k, k + W5) for k in keys], list(metrics),
                    "5 minus 3 sentences, per model")
    return "\n".join(PT.LINES)


def main():
    items = collect()
    shares = {l: sum(it["label_3"] == l for it in items) / len(items) for l in LABELS}
    rng = random.Random(SEED)
    sample = []
    for l in LABELS:
        pool = [it for it in items if it["label_3"] == l]
        sample += rng.sample(pool, min(PER_LABEL, len(pool)))
    done, records = {}, []
    if os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                records.append(r)
                if "key5" not in r:  # sample replies
                    done[(r["key"], r["window"])] = r
    todo = [(it, k) for it in sample for k in (1, 5) if (it["key"], k) not in done]
    print(f"{len(items)} distinct judged inputs; sample {len(sample)}; still to judge: {len(todo)} "
          f"(windows 1 and 5; window 3 = current labels)")
    if todo and "--report" not in sys.argv:
        est = sum(1 for it, k in todo if RJ._needs_call(checks_with_window(it["text"], k)[it["check_idx"]]))
        if input(f"Call {C.JUDGE_MODEL} about {est} times (about USD {C.JUDGE_COST_PER_CALL_USD * est:.2f})? "
                 "[y/N] ").strip().lower() != "y":
            return
        with ThreadPoolExecutor(max_workers=WORKERS) as pool, open(OUT, "a", encoding="utf-8") as f:
            futs = [pool.submit(judge_one, it, k) for it, k in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    r = fut.result()
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    done[(r["key"], r["window"])] = r
                    records.append(r)
                except Exception as e:  # noqa: BLE001  (not saved -> retried next time)
                    print("  failed:", repr(e)[:120])
                if i % 50 == 0:
                    print(f"  judged {i}/{len(todo)}", flush=True)
    text = report(sample, done, shares)
    if "--full" in sys.argv:
        mode = sys.argv[sys.argv.index("--full") + 1] if sys.argv.index("--full") + 1 < len(sys.argv) else ""
        if mode not in ("rare", "all"):
            sys.exit("--full needs rare or all")
        full = full_window5(mode, records, "--report" not in sys.argv)
        if not full:
            return
        text += "\n" + full
    if text:
        with open(SUMMARY, "w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
        print(f"\nWritten to {SUMMARY}")


if __name__ == "__main__":
    main()
