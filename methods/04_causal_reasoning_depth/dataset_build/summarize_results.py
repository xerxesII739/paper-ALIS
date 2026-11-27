"""
Reads a *_results.json file produced by eval_closed_weight.py (a flat list
of per-item results) and prints/saves the accuracy summary -- the per-item
file has no aggregate number in it by itself, only individual "correct"
flags, so this is what actually answers "what's the score".

Usage:
    python summarize_results.py --in ../results/gpt-5.4-nano_results.json
    python summarize_results.py --in "../results/*_results.json" --out ../results/summary.json

Note: match on "*_results.json", not "*.json" -- the latter also matches
this script's own summary.json output file, which has a different shape
and will crash the summarizer.
"""
import argparse
import glob
import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def mode_from_filename(path, label):
    # "gpt-5.4-nano_cot_results.json" -> "cot"; falls back to "cot" for the
    # older naming convention used before --mode existed (pre-vanilla-run
    # files were always CoT).
    base = os.path.basename(path)
    for mode in ("cot", "vanilla"):
        if base == f"{label}_{mode}_results.json":
            return mode
    return "cot"


def fresh_key(by_source):
    """The fresh CausalProbe source in a run (causalprobe2026-e, causalprobe2026-h, ...)."""
    return next((k for k in by_source if k.startswith("causalprobe2026")), None)


def summarize(path):
    with open(path, encoding="utf-8") as f:
        results = json.load(f)

    label = results[0]["model"] if results else os.path.basename(path)
    mode = mode_from_filename(path, label)
    by_source = {}
    for r in results:
        by_source.setdefault(r["source"], []).append(r)

    summary = {"model": label, "mode": mode, "file": path, "by_source": {}}
    for source, items in by_source.items():
        correct = sum(1 for r in items if r["correct"])
        errors = sum(1 for r in items if r.get("error"))
        summary["by_source"][source] = {
            "accuracy": correct / len(items),
            "correct": correct,
            "total": len(items),
            "errors": errors,
        }

    fk = fresh_key(summary["by_source"])
    if fk:
        fresh = summary["by_source"][fk]["accuracy"]
        for source, stats in summary["by_source"].items():
            if source != fk:
                summary["by_source"][source]["accuracy_drop_pp"] = round(
                    (stats["accuracy"] - fresh) * 100, 1)

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out", default=None, help="optional path to save the combined summary as JSON")
    args = ap.parse_args()

    paths = []
    for pattern in args.inputs:
        paths.extend(sorted(glob.glob(pattern)))

    all_summaries = []
    for path in paths:
        summary = summarize(path)
        all_summaries.append(summary)

        print(f"\n=== {summary['model']} ({summary['mode']}) — {path} ===")
        for source, stats in summary["by_source"].items():
            line = f"  {source}: {stats['accuracy']:.1%} ({stats['correct']}/{stats['total']})"
            if stats.get("errors"):
                line += f", errors={stats['errors']}"
            if "accuracy_drop_pp" in stats:
                line += f"  [comparison -> fresh drop: {-stats['accuracy_drop_pp']:+.1f}pp]"
            print(line)

    if all_summaries:
        print("\n=== Comparison table ===")
        header = f"{'Model':<24}{'Mode':<10}{'Fresh':<12}{'Comparison':<12}"
        print(header)
        print("-" * len(header))
        for s in sorted(all_summaries, key=lambda x: (x["model"], x["mode"])):
            fk = fresh_key(s["by_source"])
            fresh = s["by_source"].get(fk, {}).get("accuracy") if fk else None
            comp_key = next((k for k in s["by_source"] if k != fk), None)
            comp = s["by_source"].get(comp_key, {}).get("accuracy") if comp_key else None
            fresh_s = f"{fresh:.1%}" if fresh is not None else "-"
            comp_s = f"{comp:.1%} ({comp_key})" if comp is not None else "-"
            print(f"{s['model']:<24}{s['mode']:<10}{fresh_s:<12}{comp_s:<12}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(all_summaries, f, ensure_ascii=False, indent=2)
        print(f"\nSaved combined summary -> {args.out}")


if __name__ == "__main__":
    main()
