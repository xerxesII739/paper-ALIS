"""
Reproduce the self-verification paper figures and the numbers quoted in the paper text.

Usage (from the method folder, Python 3.10+, Windows or Linux):
    python tools/paper_figures.py              # writes to results/paper_figures/
    python tools/paper_figures.py --out DIR    # writes somewhere else

Outputs:
    fig_labels.png    Fig. 2  share of recheck labels per main model (all rows)
    fig_levels.png    Fig. 4  accuracy and mean checks per problem by MATH level
    fig_frr_hcr.png   Fig. 3  FRR vs HCR with 95% CIs (non low-n models only)
    paper_numbers.txt the numbers used in the paper text (also printed)

Inputs are the per-run CSVs named in config.py (MODELS, ABLATION_RUNS) and
results/summary_main.csv from summarize.py. The pipeline diagram (Fig. 1) is
drawn in the paper's LaTeX (TikZ), and all tables come from summarize.py and
tools/rejudge.py validate, so none of those are produced here.
Depends only on pandas, numpy and matplotlib.
"""
import argparse
import json
import os
import sys

METHOD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, METHOD_DIR)
import config as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
# (label, colour) per judge label, in stacking order
LABELS = {"successful_correction": ("Fixed", "#1baf7a"),
          "failed_correction": ("Missed", "#4a3aa7"),
          "harmful_change": ("Broke", "#eb6834"),
          "confirmed_correct": ("Confirmed", "#2a78d6"),
          "inconclusive": ("Unclear", "#c9c7be")}
FALLBACK_ORDER = ["gemma4", "qwen", "gemini35flashlite", "deepseek", "llama32", "gpt5nano", "glm4"]
# short names used in the paper (Table tab:models), keyed by config.MODELS run key
SHORT_NAMES = {"qwen": "qwen3.5", "deepseek": "deepseek-r1", "gemma4": "gemma4",
               "llama32": "llama3.2", "glm4": "glm4", "gpt5nano": "GPT-5.4 Nano",
               "gemini35flashlite": "Gemini 3.5 FL"}
# runs shown in grey in Fig. 3: too few distinct checks, indicative only
INDICATIVE = {"llama32", "glm4"}
GREY = "#9a9a9a"
# label text position (FRR %, HCR %) per run key for Fig. 3, set by hand so that
# no label overlaps a marker, an interval or another label (checked visually)
# (text x, text y, end of the leader line on the text box as (fx, fy) in box fractions)
LABEL_POS = {"gemini35flashlite": (0.5, 13, (0.8, 0)), "gemma4": (13, 21, (1, 0)),
             "qwen": (32, 27, (0, 0)), "gpt5nano": (40, 18.5, (0, 0)),
             "deepseek": (46.5, 10.8, (0.15, 0)), "glm4": (73, 42, (0, 0)),
             "llama32": (76, 18, (1, 1))}

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888",
                     "axes.labelcolor": "#333333", "xtick.color": "#333333",
                     "ytick.color": "#333333", "savefig.dpi": 300,
                     "savefig.bbox": "tight"})


def display_name(model_name, run_key=None):
    """Short paper name: 'qwen3.5:4b' -> 'qwen3.5', 'gemini-3.5-flash-lite' -> 'Gemini 3.5 FL'."""
    if run_key in SHORT_NAMES:
        return SHORT_NAMES[run_key]
    if model_name.startswith("gpt-"):
        ver, rest = model_name[4:].split("-", 1)
        return f"GPT-{ver} {rest.replace('-', ' ').title()}"
    if model_name.startswith("gemini-"):
        ver, rest = model_name[7:].split("-", 1)
        return f"Gemini {ver} " + "".join(w[0].upper() for w in rest.split("-"))
    return model_name.split(":")[0]  # Ollama tag without the size suffix


def load_run(key):
    spec = C.resolve_run(key)
    df = pd.read_csv(spec["output_path"])
    df["correct"] = df["is_correct"].astype("boolean").fillna(False).astype(bool)
    return spec, df


def main_order(summary):
    """Main-table order: by score, rows with a low-n score last."""
    if {"score", "score_low_n", "run_key"} <= set(summary.columns):
        s = summary[summary["run_key"].isin(C.MODELS)]
        s = s.sort_values(["score_low_n", "score"], ascending=[True, False])
        return list(s["run_key"])
    return FALLBACK_ORDER


def label_counts(df):
    counts = {}
    for cell in df["recheck_labels"].dropna():
        for lab in json.loads(cell):
            counts[lab] = counts.get(lab, 0) + 1
    return counts


def fig_labels(order, runs, names, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    y = np.arange(len(order))[::-1]
    for i, k in enumerate(order):
        cnt = label_counts(runs[k])
        n = sum(cnt.values())
        left = 0.0
        for lab, (txt, col) in LABELS.items():
            w = 100 * cnt.get(lab, 0) / n if n else 0
            ax.barh(y[i], w, left=left, color=col, edgecolor="white", linewidth=0.8,
                    height=0.6, label=txt if i == 0 else None)
            left += w
        ax.text(101, y[i], f"n={n:,}", va="center", fontsize=7, color="#555555")
    ax.set_yticks(y, [names[k] for k in order], fontsize=9.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of detected checks (%)")
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
              fontsize=7, handlelength=1, columnspacing=1, handletextpad=0.5)
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(out, "fig_labels.png"), bbox_inches=None)
    plt.close(fig)


def fig_levels(order, runs, names, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.3))
    for i, k in enumerate(order):
        g = runs[k].groupby("level")
        acc = 100 * g["correct"].mean()
        # rounded to 0.1 as quoted in the text; log axis draws zero at 0.05
        chk = g["num_rechecks"].mean().round(1).replace(0, 0.05)
        kw = dict(color=COLORS[i], marker=MARKERS[i], markersize=4.5, linewidth=1.4,
                  label=names[k])
        a.plot(acc.index, acc.values, **kw)
        b.plot(chk.index, chk.values, **kw)
    a.set_ylim(0, 100)
    a.set_ylabel("Accuracy (%)")
    a.set_title("(a) Accuracy", fontsize=8.5)
    b.set_yscale("log")
    b.set_yticks([0.1, 1, 10, 50], ["0.1", "1", "10", "50"])
    b.set_ylabel("Mean checks per problem (log)")
    b.set_title("(b) Visible self-checks", fontsize=8.5)
    for ax in (a, b):
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlabel("MATH500 difficulty level")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    h, lab = a.get_legend_handles_labels()
    fig.legend(h, lab, ncol=len(order), loc="lower center", bbox_to_anchor=(0.5, -0.12),
               frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_levels.png"))
    plt.close(fig)


def fig_frr_hcr(order, summary, names, out):
    s = summary.set_index("run_key")
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for i, k in enumerate(order):
        r = s.loc[k]
        if r["frr_low_n"] or r["hcr_low_n"]:
            continue
        grey = k in INDICATIVE
        col = GREY if grey else COLORS[i]
        x, y = 100 * r["frr"], 100 * r["hcr"]
        xerr = [[x - 100 * r["frr_ci_low"]], [100 * r["frr_ci_high"] - x]]
        yerr = [[y - 100 * r["hcr_ci_low"]], [100 * r["hcr_ci_high"] - y]]
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt=MARKERS[i], color=col,
                    markersize=5, markeredgecolor="white", markeredgewidth=0.7,
                    elinewidth=0.8 if grey else 1, capsize=2, zorder=2 if grey else 3)
        tx, ty, rel = LABEL_POS.get(k, (x + 5, y + 8, (0, 0)))
        ax.annotate(names[k] + (" *" if grey else ""), (x, y), xytext=(tx, ty), fontsize=7,
                    color="#888888" if grey else "#333333",
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"),
                    arrowprops=dict(arrowstyle="-", color="#999999", linewidth=0.6,
                                    relpos=rel, shrinkA=0, shrinkB=2), zorder=4)
    ax.text(2, 64, "better = lower left", fontsize=7, color="#666666")
    ax.text(104, 64, "* indicative only", fontsize=6.5, color="#888888", ha="right")
    ax.set_xlim(0, 106)
    ax.set_ylim(0, 70)
    ax.set_yticks(range(0, 70, 10))
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("FRR: wrong claims left wrong (%)")
    ax.set_ylabel("HCR: correct claims broken (%)")
    ax.grid(color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.savefig(os.path.join(out, "fig_frr_hcr.png"))
    plt.close(fig)


def paper_numbers(order, runs, names, abl):
    L = []
    for k in order:
        d, nm = runs[k], names[k]
        g = d.groupby("level")
        acc = (100 * g["correct"].mean()).round(1).to_dict()
        chk = g["num_rechecks"].mean().round(1).to_dict()
        cnt = label_counts(d)
        judged = sum(v for lab, v in cnt.items() if lab not in ("inconclusive", "not_classified"))
        no_fix = cnt.get("harmful_change", 0) + cnt.get("failed_correction", 0) \
            + cnt.get("confirmed_correct", 0)
        L += [f"[{nm}]",
              f"  accuracy by level (%): {acc}",
              f"  mean checks by level: {chk}",
              "  mean checks correct / wrong (incl. no answer): "
              f"{d.loc[d['correct'], 'num_rechecks'].mean():.1f} / "
              f"{d.loc[~d['correct'], 'num_rechecks'].mean():.1f}",
              "  labels: " + ", ".join(f"{LABELS[lab][0].lower()} {cnt.get(lab, 0)}" for lab in LABELS)
              + f", not_classified {cnt.get('not_classified', 0)}",
              f"  % no fix (harmful+failed+confirmed / labelled excl. unclear): "
              f"{100 * no_fix / judged:.1f}" if judged else "  % no fix: n/a",
              f"  wrap-ups used: {int(d['wrapup_used'].sum())}, "
              f"truncated (no answer): {int(d['is_correct'].isna().sum())}",
              f"  total response time: {d['response_time_sec'].sum() / 3600:.2f} h"]
    main_total = sum(int(runs[k]["num_rechecks"].sum()) for k in order)
    abl_total = sum(int(d["num_rechecks"].sum()) for d in abl.values())
    L += ["", f"Total checks, main runs: {main_total:,}",
          f"Total checks, incl. ablation: {main_total + abl_total:,}", "",
          "Closed runs: median response length (chars) and median response time (s)"]
    closed = {k: runs[k] for k in order if C.MODELS[k]["backend"] != "ollama"}
    closed.update(abl)
    for k, d in closed.items():
        spec = C.resolve_run(k)
        L.append(f"  {names[spec['base_key']]:<14} {spec['reasoning_setting']:<32} "
                 f"{d['full_response'].fillna('').str.len().median():>7.1f} chars  "
                 f"{d['response_time_sec'].median():>6.2f} s")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(C.RESULTS_DIR, "paper_figures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    summary = pd.read_csv(os.path.join(C.RESULTS_DIR, "summary_main.csv"))
    order = main_order(summary)
    names = {k: display_name(m["model_name"], k) for k, m in C.MODELS.items()}
    runs = {k: load_run(k)[1] for k in order}
    abl = {k: load_run(k)[1] for k in C.ABLATION_RUNS
           if os.path.exists(C.resolve_run(k)["output_path"])}

    fig_labels(order, runs, names, args.out)
    fig_levels(order, runs, names, args.out)
    fig_frr_hcr(order, summary, names, args.out)
    text = paper_numbers(order, runs, names, abl)
    print(text)
    with open(os.path.join(args.out, "paper_numbers.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nWrote 3 figures and paper_numbers.txt to {args.out}")


if __name__ == "__main__":
    main()
