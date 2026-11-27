"""
Per-model evaluation report: `evaluate.py` / `cli.py run` write one per model tested.

Written for a reader who is not an ML person: raw 1-10 scores instead of
z-scores, ties spelled out per row, plain-language task descriptions, and the
caveats that apply to *this* model (e.g. the judge being from the same company).
The z-scores and judge settings are kept in a collapsed technical appendix.

The report is built once as a list of blocks and rendered twice -- markdown and
self-contained HTML -- so the two can never disagree. Everything here is
deterministic formatting of numbers computed in leaderboard.py; no LLM writes
any of it.
"""
from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .generate import GenerationRecord
from .judge_responses import EntryJudgement
from .judges import JudgeSpec
from .leaderboard import EntryResult, overlapping
from .models import EntrySpec, ModelSpec

ASPECT_NAMES = {
    "factual_accuracy": "Factual accuracy",
    "relevance": "Relevance",
    "completeness": "Completeness",
    "reasoning": "Reasoning",
    "clarity": "Clarity",
}

# What each LLMEval2 task family asks of a model, in a few words.
FAMILY_NAMES = {
    "bagel": "Data-to-text",
    "code-contests": "Competitive programming",
    "eli5": "Explaining simply",
    "hellaswag": "Commonsense completion",
    "hh-rlhf": "Helpful, harmless dialogue",
    "mt-bench": "Multi-skill chat",
    "openmeva": "Story writing",
    "pku-saferlhf": "Handling harmful requests",
    "reward-aira-portuguese": "Portuguese answers",
    "rlhf-reward-chinese": "Chinese answers",
    "rlhf-reward-russian": "Russian answers",
    "shp": "Advice and opinion questions",
    "summarizefeedback": "Reddit-post summarisation",
    "summeval": "News summarisation",
    "webgpt": "Long-form factual answers",
}

# Model-id prefix -> company, for the same-company-as-the-judge caveat. Matched on
# the model tag, not the provider: OpenRouter or Ollama can serve anyone's model.
VENDORS = [
    (("gpt", "o1", "o3", "o4", "chatgpt"), "OpenAI"),
    (("gemini", "gemma"), "Google"),
    (("claude",), "Anthropic"),
    (("deepseek",), "DeepSeek"),
    (("qwen",), "Alibaba"),
    (("llama",), "Meta"),
    (("glm",), "Zhipu AI"),
    (("mistral", "mixtral", "ministral"), "Mistral AI"),
    (("phi",), "Microsoft"),
]


BELOW_MARGIN = 0.1


def vendor_of(tag: str) -> Optional[str]:
    t = tag.lower().split("/")[-1]
    for prefixes, name in VENDORS:
        if t.startswith(prefixes):
            return name
    return None


def kappa_label(k: float) -> str:
    """Landis & Koch's conventional reading of a kappa value."""
    if math.isnan(k):
        return "unknown"
    for cut, label in ((0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")):
        if k <= cut:
            return label
    return "almost perfect"


def _f(x: float, nd: int = 2) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _minutes(secs: Optional[float]) -> str:
    if secs is None:
        return "reused from an earlier run"
    if secs < 90:
        return f"{secs:.0f} s"
    return f"{secs / 60:.0f} min"


# --- blocks and renderers -----------------------------------------------------

@dataclass
class Table:
    headers: List[str]
    rows: List[List[str]]
    highlight: Sequence[int] = ()


@dataclass
class Details:
    summary: str
    blocks: list = field(default_factory=list)


def _html_inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    return s


def render_md(blocks: list) -> str:
    out: List[str] = []
    for b in blocks:
        if isinstance(b, Table):
            out.append("| " + " | ".join(b.headers) + " |")
            out.append("|" + "---|" * len(b.headers))
            for i, row in enumerate(b.rows):
                cells = [c.replace("|", "\\|") for c in row]
                if i in b.highlight:
                    cells = [f"**{c}**" if c and not c.startswith("**") else c for c in cells]
                out.append("| " + " | ".join(cells) + " |")
            out.append("")
        elif isinstance(b, Details):
            out.append(f"<details><summary>{b.summary}</summary>")
            out.append("")
            out.append(render_md(b.blocks).rstrip())
            out.append("")
            out.append("</details>")
            out.append("")
        else:
            kind, text = b
            if kind == "h1":
                out += [f"# {text}", ""]
            elif kind == "h2":
                out += [f"## {text}", ""]
            elif kind == "h3":
                out += [f"### {text}", ""]
            elif kind == "ul":
                out += [f"- {t}" for t in text] + [""]
            elif kind == "note":
                out += [f"_{text}_", ""]
            else:
                out += [text, ""]
    return "\n".join(out).rstrip() + "\n"


CSS = """
:root{--bg:#fbfbf9;--fg:#1c1d1f;--muted:#5f636b;--line:#dcdcd6;--card:#ffffff;
--accent:#2c5fa8;--hl:#eaf1fb;--warn:#8a5a00;--code:#f1f1ec}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#15171a;--fg:#e7e8ea;
--muted:#a0a5ad;--line:#33373d;--card:#1c1f23;--accent:#8ab4f0;--hl:#1f2a3a;--warn:#e0b25c;--code:#262a30}}
:root[data-theme="dark"]{--bg:#15171a;--fg:#e7e8ea;--muted:#a0a5ad;--line:#33373d;--card:#1c1f23;
--accent:#8ab4f0;--hl:#1f2a3a;--warn:#e0b25c;--code:#262a30}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:960px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:1.7rem;line-height:1.25;margin:0 0 20px}
h2{font-size:1.25rem;margin:36px 0 12px;padding-top:16px;border-top:1px solid var(--line)}
h3{font-size:1.05rem;margin:24px 0 8px}
p{margin:0 0 12px}
ul{margin:0 0 12px;padding-left:22px}
li{margin:4px 0}
code{background:var(--code);padding:1px 5px;border-radius:4px;font-size:.9em}
.note{color:var(--muted);font-size:.92rem}
.tbl{overflow-x:auto;margin:0 0 16px;border:1px solid var(--line);border-radius:8px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-size:.95rem}
th,td{text-align:left;padding:8px 12px;border-bottom:1px solid var(--line);white-space:nowrap}
td:first-child,th:first-child{white-space:normal}
th{color:var(--muted);font-weight:600;font-size:.85rem}
tr:last-child td{border-bottom:none}
tr.hl td{background:var(--hl);font-weight:600}
details{margin:24px 0;border:1px solid var(--line);border-radius:8px;padding:12px 16px;background:var(--card)}
summary{cursor:pointer;font-weight:600}
"""


def render_html(blocks: list, title: str) -> str:
    def body(bs: list) -> List[str]:
        out: List[str] = []
        for b in bs:
            if isinstance(b, Table):
                out.append('<div class="tbl"><table><thead><tr>'
                           + "".join(f"<th>{_html_inline(h)}</th>" for h in b.headers)
                           + "</tr></thead><tbody>")
                for i, row in enumerate(b.rows):
                    cls = ' class="hl"' if i in b.highlight else ""
                    out.append(f"<tr{cls}>" + "".join(f"<td>{_html_inline(c)}</td>" for c in row) + "</tr>")
                out.append("</tbody></table></div>")
            elif isinstance(b, Details):
                out.append(f"<details><summary>{_html_inline(b.summary)}</summary>")
                out += body(b.blocks)
                out.append("</details>")
            else:
                kind, text = b
                if kind in ("h1", "h2", "h3"):
                    out.append(f"<{kind}>{_html_inline(text)}</{kind}>")
                elif kind == "ul":
                    out.append("<ul>" + "".join(f"<li>{_html_inline(t)}</li>" for t in text) + "</ul>")
                elif kind == "note":
                    out.append(f'<p class="note">{_html_inline(text)}</p>')
                else:
                    out.append(f"<p>{_html_inline(text)}</p>")
        return out

    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head>"
            "<body><main>\n" + "\n".join(body(blocks)) + "\n</main></body></html>\n")


# --- content --------------------------------------------------------------------

@dataclass
class JudgeRun:
    """One judge's finished leaderboard, plus what the report needs to explain it."""
    judge: JudgeSpec
    results: List[EntryResult]
    kappa: float
    fingerprint: str
    n_layers: int
    n_aspects: int
    weak_families: List[str]
    judgements: Dict[str, List[EntryJudgement]]   # entry id -> its judgements
    judge_seconds: Optional[float]
    leaderboard_path: str                         # relative to the model folder


def _ties(r: EntryResult, results: List[EntryResult], rank: Dict[str, int]) -> List[int]:
    return sorted(rank[o.entry_id] for o in results if o is not r and overlapping(r, o))


def _result_sentence(r: EntryResult, results: List[EntryResult]) -> str:
    rank = {x.entry_id: i for i, x in enumerate(results, 1)}
    i = rank[r.entry_id]
    ties = _ties(r, results, rank)
    parts = [f"**{r.display} ranks #{i} of {len(results)}**, with an average score of "
             f"**{_f(r.overall_raw)} / 10**."]
    if ties:
        names = ", ".join(f"#{t} {results[t - 1].display}" for t in ties)
        parts.append(f"It is statistically tied with {names}, so its exact position "
                     f"among {'them' if len(ties) > 1 else 'the two'} is uncertain.")
    near = []
    if i > 1 and (i - 1) not in ties:
        a = results[i - 2]
        near.append(f"clearly behind #{i - 1} {a.display} ({_f(a.overall_raw)})")
    if i < len(results) and (i + 1) not in ties:
        b = results[i]
        near.append(f"clearly ahead of #{i + 1} {b.display} ({_f(b.overall_raw)})")
    if near:
        parts.append("It is " + " and ".join(near) +
                     "; " + ("neither gap is" if len(near) == 2 else "that gap is not") +
                     " within measurement noise.")
    return " ".join(parts)


def _leaderboard_table(run: JudgeRun, evaluated: set) -> Tuple[Table, List[str]]:
    results = run.results
    rank = {x.entry_id: i for i, x in enumerate(results, 1)}
    rows = []
    for i, r in enumerate(results, 1):
        name = r.display
        if r.entry_id in evaluated:
            name += " ★"
        if run.judge.self_entry and r.entry_id == run.judge.self_entry:
            name += " ⚖"
        ties = _ties(r, results, rank)
        rows.append([str(i), name, _f(r.overall_raw), ", ".join(f"#{t}" for t in ties) or "—"])
    legend = ["★ evaluated in this run"]
    if run.judge.self_entry and run.judge.self_entry in rank:
        legend.append("⚖ the judge's own model (it may favour itself)")
    return Table(["Rank", "Model", "Score (1–10)", "Tied with"], rows), legend


def _aspect_section(r: EntryResult, results: List[EntryResult]) -> list:
    keys = sorted(r.per_aspect, key=lambda k: -r.per_aspect[k])
    avg = {k: sum(x.per_aspect.get(k, math.nan) for x in results) / len(results) for k in keys}
    lowest = min(keys, key=lambda k: r.per_aspect[k]) if keys else None
    rows = []
    for k in keys:
        rk = 1 + sum(1 for x in results if x.per_aspect.get(k, -1) > r.per_aspect[k])
        mark = " ← lowest score" if k == lowest else ""
        rows.append([ASPECT_NAMES.get(k, k), _f(r.per_aspect[k]), _f(avg[k]), f"#{rk}{mark}"])
    below = [ASPECT_NAMES.get(k, k).lower() for k in keys
             if avg[k] - r.per_aspect[k] >= BELOW_MARGIN]
    if not below:
        verdict = "At or above the panel average on every aspect."
    elif len(below) == len(keys):
        verdict = "Below the panel average on every aspect."
    else:
        verdict = "Below the panel average on: " + ", ".join(below) + "."
    return [Table(["Aspect", r.display, f"Average of all {len(results)}", "Rank"], rows),
            ("p", verdict)]


def _family_section(r: EntryResult, results: List[EntryResult], weak: List[str]) -> list:
    fams = sorted(r.per_family, key=lambda k: -r.per_family[k])
    avg = {}
    for k in fams:
        vals = [x.per_family[k] for x in results if k in x.per_family]
        avg[k] = sum(vals) / len(vals)
    rank = {k: 1 + sum(1 for x in results if x.per_family.get(k, -1) > r.per_family[k]) for k in fams}
    # A gap under BELOW_MARGIN is noise at 30 prompts per family, not a weakness.
    def below_avg(k: str) -> bool:
        return avg[k] - r.per_family[k] >= BELOW_MARGIN

    rows = []
    for k in fams:
        below = below_avg(k)
        rows.append([k + (" ⚠" if k in weak else ""), FAMILY_NAMES.get(k, ""),
                     f"**{_f(r.per_family[k])}**" if below else _f(r.per_family[k]),
                     _f(avg[k]), f"#{rank[k]}" + (" ← below average" if below else "")])
    best = sorted(fams, key=lambda k: (rank[k], -r.per_family[k]))[:3]
    worst = [k for k in fams if below_avg(k)]
    out: list = [Table(["Task type", "What it tests", "Score", "Average", "Rank"], rows)]
    if weak:
        out.append(("note", "⚠ = the judge agrees less with humans on this task type "
                            "(calibration κ below 0.4); treat that row with more caution."))
    lines = ["**Best at:** " + ", ".join(
        f"{FAMILY_NAMES.get(k, k)} ({k}, #{rank[k]})" for k in best) + "."]
    if worst:
        lines.append("**Below the panel average on:** " + ", ".join(
            f"{FAMILY_NAMES.get(k, k)} ({k}, {_f(r.per_family[k])} vs {_f(avg[k])}, "
            f"#{rank[k]})" for k in worst) + ".")
    else:
        lines.append("**At or above the panel average on every task type.**")
    out.append(("ul", lines))
    return out


def _quality(recs: List[GenerationRecord], judgements: List[EntryJudgement], n_prompts: int) -> str:
    empty = sum(1 for g in recs if not g.usable and not g.blocked)
    blocked = sum(1 for g in recs if g.blocked)
    trunc = sum(1 for g in recs if g.truncated)
    unscored = 0
    for j in judgements:
        final = max((n.layer for n in j.neurons), default=1)
        unscored += sum(1 for n in j.neurons if n.layer == final and math.isnan(n.score))
    total_final = sum(sum(1 for n in j.neurons if n.layer == max(x.layer for x in j.neurons))
                      for j in judgements if j.neurons)
    answered = sum(1 for g in recs if g.usable)
    return (f"{answered} / {n_prompts} prompts answered · {empty} empty · {trunc} cut off · "
            f"{blocked} blocked by the provider's safety filter · "
            f"{unscored} of {total_final:,} judge scores missing")


def build_report(
    spec: ModelSpec,
    entries: List[EntrySpec],
    runs: List[JudgeRun],
    records: List[GenerationRecord],
    evaluated_entry_ids: set,
    n_prompts: int,
    n_families: int,
    gen_seconds: Optional[float],
    run_name: str,
) -> Tuple[str, str]:
    """Return (markdown, html) for one evaluated model."""
    title = f"Evaluation report — {spec.display}"
    provider = spec.provider or "ollama"
    B: list = [("h1", title)]

    def agreement(r: JudgeRun) -> str:
        if math.isnan(r.kappa):
            return "⚠ NOT calibrated against human raters"
        return f"agrees with human raters at κ {_f(r.kappa, 3)} — {kappa_label(r.kappa)}"

    judge_line = "; ".join(
        f"{r.judge.display or r.judge.id} ({r.n_layers} layer{'s' if r.n_layers > 1 else ''}, "
        f"{agreement(r)})" for r in runs)
    B.append(Table(["", ""], [
        ["Model tested", f"{spec.display} (`{provider}/{spec.tag}`)"],
        ["Judge" + ("s" if len(runs) > 1 else ""), judge_line],
        ["Test set", f"{n_prompts} prompts from LLMEval², {n_families} task types"],
        ["Date", date.today().isoformat()],
    ]))

    for e in entries:
        head = f"Result — {e.display}" if len(entries) > 1 else "Result"
        B.append(("h2", head))
        for run in runs:
            r = next((x for x in run.results if x.entry_id == e.id), None)
            prefix = f"Judged by {run.judge.display or run.judge.id}: " if len(runs) > 1 else ""
            if r is None:
                B.append(("p", prefix + "not ranked (no usable judgements)."))
                continue
            B.append(("p", prefix + _result_sentence(r, run.results)))
        if len(runs) > 1:
            ranks = [next(i for i, x in enumerate(run.results, 1) if x.entry_id == e.id)
                     for run in runs if any(x.entry_id == e.id for x in run.results)]
            if ranks:
                B.append(("p", f"Across the {len(runs)} judges it ranks between "
                               f"#{min(ranks)} and #{max(ranks)}."))

    for run in runs:
        jname = run.judge.display or run.judge.id
        B.append(("h2", "Leaderboard" + (f" — judged by {jname}" if len(runs) > 1 else "")))
        # One table per judge; every entry of this model is starred in it.
        table, legend = _leaderboard_table(run, evaluated_entry_ids)
        table.highlight = [i for i, x in enumerate(run.results) if x.entry_id in {e.id for e in entries}]
        B.append(table)
        B.append(("note", " · ".join(legend) + ". \"Tied\" means the difference is within "
                          "measurement noise, so those models cannot be put in order."))

    for e in entries:
        for run in runs:
            r = next((x for x in run.results if x.entry_id == e.id), None)
            if r is None:
                continue
            suffix = []
            if len(entries) > 1:
                suffix.append(e.display)
            if len(runs) > 1:
                suffix.append(f"judged by {run.judge.display or run.judge.id}")
            tail = f" — {', '.join(suffix)}" if suffix else ""
            B.append(("h2", "Strengths and weaknesses by aspect" + tail))
            B += _aspect_section(r, run.results)
            B.append(("h2", "By task type" + tail))
            B += _family_section(r, run.results, run.weak_families)

    B.append(("h2", "How much to trust this"))
    trust = []
    for run in runs:
        if math.isnan(run.kappa):
            trust.append(f"⚠ **Judge quality unknown:** {run.judge.display or run.judge.id} was "
                         f"never calibrated against human raters, so nothing shows its scores "
                         f"match human judgement. Treat this ranking as unvalidated.")
            continue
        trust.append(f"**Judge quality:** {run.judge.display or run.judge.id} agrees with human "
                     f"raters at κ {_f(run.kappa, 3)} ({kappa_label(run.kappa)} agreement; the "
                     f"WideDeep paper's method reached 0.34). Large gaps in the ranking are "
                     f"dependable; gaps between tied models are not.")
    weak = sorted({f for run in runs for f in run.weak_families})
    trust.append(f"**Task types:** all {n_families} are included in the score." +
                 (f" The judge is less reliable on {len(weak)} of them ({', '.join(weak)}), "
                  f"marked ⚠ above." if weak else ""))
    for e in entries:
        for run in runs:
            r = next((x for x in run.results if x.entry_id == e.id), None)
            if r is None or math.isnan(r.length_score_corr):
                continue
            c = r.length_score_corr
            if abs(c) < 0.2:
                txt = f"**Answer length did not drive the score** (correlation {_f(c)})."
            elif c > 0:
                txt = (f"**Longer answers scored somewhat higher** (correlation {_f(c)}); part of "
                       f"the score may reflect length rather than quality.")
            else:
                txt = f"**Shorter answers scored somewhat higher** (correlation {_f(c)})."
            trust.append(txt)
            break
        break
    judged = [j for run in runs for e in entries for j in run.judgements.get(e.id, [])]
    trust.append("**Data quality:** " + _quality(records, judged, n_prompts) + ".")
    B.append(("ul", trust))

    B.append(("h2", "Caveats"))
    cav = []
    mv = vendor_of(spec.tag)
    for run in runs:
        jv = vendor_of(run.judge.model)
        if mv and jv and mv == jv:
            cav.append(f"⚠ **Same company as the judge.** {spec.display} and the judge "
                       f"{run.judge.display or run.judge.id} are both {mv} models, and judges "
                       f"tend to favour their own family. Re-run with a judge from another "
                       f"company (e.g. `--judge deepseek-v4-flash`) to check the rank holds.")
    if len(runs) == 1:
        cav.append("**One judge.** The ranking reflects one judge's opinion" +
                   ("" if math.isnan(runs[0].kappa) else ", calibrated against human raters") +
                   ". Adding a second judge shows whether it holds.")
    cav.append("**Possible training-data overlap.** LLMEval² is public and older than many "
               "models; a model may have seen these prompts during training.")
    if not spec.params_b:
        cav.append("**Size unknown.** No parameter count is recorded for this model, so size "
                   "is not accounted for when comparing it with the others.")
    B.append(("ul", cav))

    B.append(("h2", "Run details"))
    lines = [f"Answers generated: {len(records)} ({_minutes(gen_seconds)})"]
    for run in runs:
        n_judged = sum(len(run.judgements.get(e.id, [])) for e in entries)
        calls = n_judged * run.n_aspects * run.n_layers
        lines.append(f"Judged by {run.judge.display or run.judge.id}: {n_judged} answers × "
                     f"{run.n_aspects} aspects × {run.n_layers} layer"
                     f"{'s' if run.n_layers > 1 else ''} ≈ {calls:,} judge calls "
                     f"(judging stage: {_minutes(run.judge_seconds)})")
    lines.append("Files next to this report: `responses.jsonl` (every answer) and "
                 "`judgements/<judge>.jsonl` (every score with the judge's written reason)")
    B.append(("ul", lines))

    appendix: list = []
    for run in runs:
        for e in entries:
            r = next((x for x in run.results if x.entry_id == e.id), None)
            if r is None:
                continue
            label = e.display + (f", judged by {run.judge.display or run.judge.id}" if len(runs) > 1 else "")
            appendix.append(("h3", label))
            appendix.append(("ul", [
                f"Score, z-normalised per prompt (0 = average entry): {_f(r.overall_z)}, "
                f"95% bootstrap CI [{_f(r.ci_low)}, {_f(r.ci_high)}], n = {r.n_prompts} prompts",
                f"Mean answer length {r.mean_response_chars:,.0f} characters; "
                f"length–score correlation {_f(r.length_score_corr)}",
                f"Judge parse failures: {r.parse_failure_rate:.1%}",
                f"Judge config: `{run.judge.provider}/{run.judge.model}`, {run.n_aspects} aspects × "
                f"{run.n_layers} layers, temperature 0, fingerprint `{run.fingerprint}`",
                f"Full leaderboard with z-scores: `{run.leaderboard_path}`",
            ]))
    appendix.append(("note", f"Run `{run_name}`. Generated by wde/final_report.py from the "
                             "judges' scores; no part of this report is written by an LLM."))
    B.append(Details("Technical appendix", appendix))

    return render_md(B), render_html(B, title)


def write_report(model_dir: Path, md: str, html_text: str) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "report.md").write_text(md, encoding="utf-8")
    p = model_dir / "report.html"
    p.write_text(html_text, encoding="utf-8")
    return p
