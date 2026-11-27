"""
Builds an Excel control sheet for the team's manual review of every generated
CausalProbe2026 item -- splits them evenly across team members and records
the AI verify flags (and, for E, Claude's own earlier full-review decision as
a reference column), leaving the team's own decision columns blank for them
to fill in. "Team Decision" is a Keep/Drop dropdown so the Summary tab counts
are exact.

Usage (E, original behaviour):
    python build_review_control_sheet.py \
        --dataset ../benchmarks/CausalProbe2026/CausalProbe2026-E.verified.json \
        --drop-ids drop_ids.txt \
        --out ../CausalProbe2026_Review_Control_Sheet.xlsx

Usage (H: no Claude columns, show the correct/false cause-effect pairs):
    python build_review_control_sheet.py \
        --dataset ../benchmarks/CausalProbe2026/CausalProbe2026-H.verified.json \
        --title CausalProbe2026-H --no-claude --show-pairs \
        --out "../Control Sheet - Causal H 2026.xlsx"
"""
import argparse
import json
import os
import re

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

TEAM = [
    "Fajar Hidayat",
    "Wpj Alexandro Sianipar",
    "Rendra Budi Hutama",
    "Yogi Jaya Kusuma",
    "Gemy Faizi Putradimi",
]

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(name="Arial", bold=True, color="FFFFFF")
BODY_FONT = Font(name="Arial", size=10)
WRAP = Alignment(wrap_text=True, vertical="top")
FILL_IN_FILL = PatternFill("solid", fgColor="FFF2CC")

WIDTHS = {
    "ID": 6, "Assigned To": 20, "Topic": 16, "Context": 50, "Question": 40,
    "Choice 1": 28, "Choice 2": 28, "Choice 3": 28, "Choice 4": 28,
    "Marked Answer": 12, "Verify Check 1": 12, "Verify Check 1 Reason": 30,
    "Verify Check 2": 13, "Correct Pair(s)": 40, "False Pair(s)": 40,
    "Claude Suggested Decision": 18, "Claude Reason": 30,
    "Team Decision": 14, "Team Reason": 30,
}


def load_drop_reasons(path):
    reasons = {}
    if not path or not os.path.exists(path):
        return reasons
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)
            if len(line) == 2 and line[0].strip().isdigit():
                reasons[int(line[0].strip())] = line[1].strip()
    return reasons


def assign_reviewers(n, team):
    per_person = -(-n // len(team))  # ceil division
    assignments = []
    for i in range(n):
        assignments.append(team[min(i // per_person, len(team) - 1)])
    return assignments


def pairs_text(pairs):
    return "\n".join(f"{i}. {p.get('cause', '')}  ->  {p.get('effect', '')}"
                     for i, p in enumerate(pairs or [], 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks",
        "CausalProbe2026", "CausalProbe2026-E.verified.json"))
    ap.add_argument("--drop-ids", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "drop_ids.txt"))
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..",
        "CausalProbe2026_Review_Control_Sheet.xlsx"))
    ap.add_argument("--title", default="CausalProbe2026-E",
                     help="dataset name shown on the Instructions tab")
    ap.add_argument("--no-claude", action="store_true",
                     help="omit the 'Claude Suggested Decision' / 'Claude Reason' columns")
    ap.add_argument("--team-criteria", action="store_true",
                     help="add the team's three review rules to the Instructions tab "
                          "(answer must be in the context; unexplained abbreviations; "
                          "words missing from the context)")
    ap.add_argument("--team-drops", nargs="+", default=None,
                     help="file(s) of 'id  # reason' lines; pre-fills Team Decision = Drop (and Team "
                          "Reason) for those items, for the reviewers to confirm or change. With "
                          "several files, the first reason found for an id is used")
    ap.add_argument("--team-drop-flagged", action="store_true",
                     help="also pre-fill Drop for every item the GPT-4.1 verification flagged")
    ap.add_argument("--team-drop-claude", action="store_true",
                     help="also pre-fill Drop for every item in Claude's drop list (--drop-ids)")
    ap.add_argument("--team-keep-rest", action="store_true",
                     help="pre-fill Team Decision = Keep for every item not pre-filled as Drop")
    ap.add_argument("--show-pairs", action="store_true",
                     help="add Correct Pair(s) / False Pair(s) columns (CausalProbe-H items)")
    args = ap.parse_args()
    use_claude = not args.no_claude

    with open(args.dataset, encoding="utf-8") as f:
        items = json.load(f)
    items.sort(key=lambda x: x["id"])
    n = len(items)
    per_person = -(-n // len(TEAM))

    drop_reasons = load_drop_reasons(args.drop_ids) if use_claude else {}
    team_reasons = {}
    for path in (args.team_drops or []):
        for k, r in load_drop_reasons(path).items():
            team_reasons.setdefault(k, r)
    if args.team_drop_flagged or args.team_drop_claude:
        for it in items:
            iid = it["id"]
            flagged = args.team_drop_flagged and (it.get("verify_check1", "passed") != "passed"
                                                  or it.get("verify_check2") == "mismatch")
            in_claude = args.team_drop_claude and iid in drop_reasons
            if iid in team_reasons:  # already a rule-based Drop: just note the other sources
                extra = []
                if flagged:
                    extra.append("Also flagged by GPT-4.1.")
                if in_claude:
                    extra.append("Also dropped in Claude's check.")
                if extra:
                    team_reasons[iid] = team_reasons[iid] + " " + " ".join(extra)
            elif flagged and in_claude:
                team_reasons[iid] = ("Flagged by GPT-4.1 and dropped in Claude's check "
                                     "(see Verify Check 1 Reason and Claude Reason).")
            elif flagged:
                team_reasons[iid] = "Flagged by GPT-4.1 verification (see Verify Check 1 Reason)."
            elif in_claude:
                team_reasons[iid] = "Dropped in Claude's check (see Claude Reason)."
    reviewers = assign_reviewers(n, TEAM)

    wb = Workbook()

    # --- Instructions sheet ---
    ws0 = wb.active
    ws0.title = "Instructions"
    ws0.sheet_view.showGridLines = False
    lines = [
        (f"{args.title} Manual Review Control Sheet", True, 14),
        ("", False, 11),
        ("What this is for:", True, 11),
        (f"All {n} generated causal-reasoning questions, split evenly across the {len(TEAM)} team "
         f"members (about {per_person} each) on the 'Review Sheet' tab. Each item already has an "
         "automated AI check (Verify Check 1/2 columns)"
         + (" and Claude's own earlier full read-through (see 'Claude Suggested Decision' + "
            "'Claude Reason')" if use_claude else "")
         + ", but per the paper's methodology every item still needs a real human read before "
         "anything is finalized -- that's what this sheet is for.", False, 11),
        ("", False, 11),
        ("What to do:", True, 11),
        ("1. Go to the 'Review Sheet' tab and filter/sort by 'Assigned To' = your name.", False, 11),
        ("2. For each of your assigned rows, read the Context, Question, Choices and "
         "the Marked Answer. Ask: is the marked answer directly and faithfully "
         "supported by the context, with no fabricated details and no outside "
         "knowledge required? Could a reader answer from the Context alone? Are the other "
         "three choices clearly wrong (none also arguably correct)?", False, 11),
    ] + ([
        ("   Team review rules:", True, 11),
        ("   a) The answer must be stated in the Context. If the marked answer needs "
         "anything the Context does not say, propose Drop.", False, 11),
        ("   b) Abbreviations used in the Question or the marked answer must be explained in "
         "the Context (or be well known, e.g. UK, AI). An unexplained abbreviation -> propose "
         "Drop; if the Context explains it, the item can still pass.", False, 11),
        ("   c) If key words in the Question or the marked answer do not appear in the Context, "
         "propose Drop.", False, 11),
    ] if args.team_criteria else []) + [
        ("3. Pick Keep or Drop from the dropdown in 'Team Decision' and add a short "
         "'Team Reason' in your own words -- yellow columns are yours to fill in.", False, 11),
        ("4. Leave every other column untouched.", False, 11),
        ("", False, 11),
        ("Column reference:", True, 11),
        ("Verify Check 1 = passed/flagged -- an automated faithfulness+soundness+relevance "
         "check (gpt-4.1). 'flagged' items already have a reason from the AI.", False, 11),
        ("Verify Check 2 = confirmed/mismatch -- a blind independent re-answer check, only "
         "run on items that passed Check 1.", False, 11),
    ]
    if args.show_pairs:
        lines.append(("Correct Pair(s) / False Pair(s) = the cause-effect pairs the generator "
                      "extracted from the article summary, and the made-up false pairs the wrong "
                      "choices were built from. For reference only -- judge the item on its "
                      "Context, Question and Choices.", False, 11))
    if team_reasons:
        if args.team_keep_rest:
            lines.append((f"Team Decision / Team Reason are pre-filled: Drop (with a reason) for the "
                          f"{len(team_reasons)} items flagged by the verification, by Claude, or "
                          "breaking the team review rules above, and Keep for all the others. "
                          "Read each item, then confirm or change the decision.", False, 11))
        else:
            lines.append((f"Team Decision / Team Reason are pre-filled with Drop and a reason for the "
                          f"{len(team_reasons)} items that break the team review rules above. Confirm or "
                          "change them, and fill in every other row yourself.", False, 11))
    if use_claude:
        lines.append((f"Claude Suggested Decision = what Claude concluded during its own full "
                      f"{n}-item read-through ({len(drop_reasons)} total were dropped). Treat as "
                      "a second opinion, not the final word -- your own read is what counts here.",
                      False, 11))
    for row_idx, (text, bold, size) in enumerate(lines, start=1):
        cell = ws0.cell(row=row_idx, column=1, value=text)
        cell.font = Font(name="Arial", bold=bold, size=size)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws0.column_dimensions["A"].width = 110

    # --- Review Sheet ---
    ws = wb.create_sheet("Review Sheet")
    headers = ["ID", "Assigned To", "Topic", "Context", "Question",
               "Choice 1", "Choice 2", "Choice 3", "Choice 4", "Marked Answer",
               "Verify Check 1", "Verify Check 1 Reason", "Verify Check 2"]
    if args.show_pairs:
        headers += ["Correct Pair(s)", "False Pair(s)"]
    if use_claude:
        headers += ["Claude Suggested Decision", "Claude Reason"]
    headers += ["Team Decision", "Team Reason"]
    team_col = headers.index("Team Decision") + 1
    team_cols = (team_col, team_col + 1)
    team_letter = get_column_letter(team_col)
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")

    for row_idx, (item, reviewer) in enumerate(zip(items, reviewers), start=2):
        item_id = item["id"]
        row = [
            item_id, reviewer, item["topic"], item["context"], item["question"],
            item["choice_1"], item["choice_2"], item["choice_3"], item["choice_4"],
            item["answer"],
            item.get("verify_check1", ""), item.get("verify_check1_reason", ""),
            item.get("verify_check2", ""),
        ]
        if args.show_pairs:
            row += [pairs_text(item.get("correct_pairs")), pairs_text(item.get("false_pairs"))]
        if use_claude:
            row += ["Drop" if item_id in drop_reasons else "Keep",
                    drop_reasons.get(item_id, "No issue found during full review")]
        if item_id in team_reasons:
            row += ["Drop", team_reasons[item_id]]
        elif args.team_keep_rest:
            row += ["Keep", "No issue found against the team review rules."]
        else:
            row += ["", ""]
        ws.append(row)
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = BODY_FONT
            cell.alignment = WRAP
            if col_idx in team_cols:  # Team Decision / Team Reason -- fill-in columns
                cell.fill = FILL_IN_FILL

    dv = DataValidation(type="list", formula1='"Keep,Drop"', allow_blank=True,
                         showErrorMessage=True, errorTitle="Keep or Drop",
                         error="Please choose Keep or Drop from the list.")
    ws.add_data_validation(dv)
    dv.add(f"{team_letter}2:{team_letter}{n + 1}")

    for idx, name in enumerate(headers, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = WIDTHS.get(name, 20)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{n + 1}"

    # --- Summary sheet ---
    ws2 = wb.create_sheet("Summary")
    ws2.append(["Reviewer", "Assigned Count", "Team Decisions Filled In", "Keep (Team)", "Drop (Team)"])
    for col_idx in range(1, 6):
        cell = ws2.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
    last_row = n + 1
    rng_b = f"'Review Sheet'!$B$2:$B${last_row}"
    rng_t = f"'Review Sheet'!${team_letter}$2:${team_letter}${last_row}"
    for i, name in enumerate(TEAM, start=2):
        ws2.cell(row=i, column=1, value=name).font = BODY_FONT
        ws2.cell(row=i, column=2, value=f"=COUNTIF({rng_b},A{i})").font = BODY_FONT
        ws2.cell(row=i, column=3, value=f'=COUNTIFS({rng_b},A{i},{rng_t},"<>")').font = BODY_FONT
        ws2.cell(row=i, column=4, value=f'=COUNTIFS({rng_b},A{i},{rng_t},"Keep")').font = BODY_FONT
        ws2.cell(row=i, column=5, value=f'=COUNTIFS({rng_b},A{i},{rng_t},"Drop")').font = BODY_FONT
    total_row = len(TEAM) + 2
    ws2.cell(row=total_row, column=1, value="TOTAL").font = Font(name="Arial", bold=True)
    for col in "BCDE":
        ws2[f"{col}{total_row}"] = f"=SUM({col}2:{col}{total_row - 1})"
        ws2[f"{col}{total_row}"].font = Font(name="Arial", bold=True)
    for col, width in {"A": 24, "B": 16, "C": 22, "D": 12, "E": 12}.items():
        ws2.column_dimensions[col].width = width

    # --- Team Rules sheet: the three rules and which items were caught under each ---
    if args.team_criteria:
        ws3 = wb.create_sheet("Team Rules")
        rule_text = {
            1: "The answer must be stated in the Context. If the marked answer needs anything "
               "the Context does not say, propose Drop.",
            2: "Abbreviations used in the Question or the marked answer must be explained in the "
               "Context (or be well known, e.g. UK, AI). An unexplained abbreviation: propose "
               "Drop. If the Context explains it, the item can still pass.",
            3: "If key words in the Question or the marked answer do not appear in the Context, "
               "propose Drop.",
        }
        caught = {1: [], 2: [], 3: []}
        for iid, reason in sorted(team_reasons.items()):
            m = re.match(r"\[Rule (\d)\]", reason)
            if m:
                caught[int(m.group(1))].append(iid)
        ws3.append(["Rule", "What it means", "Items caught (pre-filled Drop)", "Count"])
        for col_idx in range(1, 5):
            cell = ws3.cell(row=1, column=col_idx)
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
        for rn in (1, 2, 3):
            ws3.append([f"Rule {rn}", rule_text[rn],
                        ", ".join(f"#{i}" for i in caught[rn]) or "-", len(caught[rn])])
        ws3.append(["", "Items also dropped because GPT-4.1 flagged them or Claude's check found a "
                        "problem (wrong cause, or another choice also fits) are explained in their "
                        "own Team Reason; they are not rule violations.", "", ""])
        for row in ws3.iter_rows(min_row=2):
            for cell in row:
                cell.font = BODY_FONT
                cell.alignment = WRAP
        for col, width in {"A": 10, "B": 80, "C": 36, "D": 8}.items():
            ws3.column_dimensions[col].width = width

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    wb.save(args.out)
    print(f"Saved {n} items ({len(TEAM)} reviewers x ~{per_person} each) -> {args.out}")


if __name__ == "__main__":
    main()
