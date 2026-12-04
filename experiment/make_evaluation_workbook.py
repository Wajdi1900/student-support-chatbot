"""Create the Excel file you use to score the responses by hand.

  python experiment/make_evaluation_workbook.py experiment/results/run_XXXX

What it does:
  * Sheet 'Scoring'  - one row per response, in RANDOM order, WITHOUT the model name (blind scoring).
                       Yellow cells are yours to fill in. Nothing is pre-filled: no scores are invented.
  * Sheet 'Guide'    - the exact scoring rubrics.
  * Sheet 'Key (open after scoring)' - response_id -> model. Do not open it until you have scored everything.
Use --unblinded only if you really want the model name next to each answer.

Columns starting with auto_ are computer checks that help you; they are NOT scores.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

YELLOW = PatternFill("solid", fgColor="FFF2CC")
GREY = PatternFill("solid", fgColor="D9D9D9")
HEAD = PatternFill("solid", fgColor="1F3864")

ERROR_TYPES = ["none", "wrong_fact_or_number", "missing_essential_info", "outside_knowledge_or_invented_rule",
               "wrong_or_fabricated_source", "contradicts_documents", "wrongly_abstained",
               "failed_to_abstain", "abstained_but_added_invented_details", "format_not_followed",
               "empty_or_cut_off", "other"]

GUIDE = [
    ("ACCURACY (answerable questions only)", "Compare the answer with the VERIFIED reference answer."),
    ("0", "Incorrect or materially misleading."),
    ("1", "Partially correct but missing essential information."),
    ("2", "Correct and complete according to the verified reference answer."),
    ("", ""),
    ("SOURCE-GROUNDEDNESS (answerable questions only)",
     "Judge whether the factual claims are SUPPORTED by the supplied pages - not merely whether a citation exists. "
     "Open the context (experiment/results/run_X/contexts/Qxx.txt) or the PDF page and check."),
    ("0", "Claims are unsupported or contradict the supplied evidence."),
    ("1", "Claims are partially supported by the evidence."),
    ("2", "All material factual claims are supported by the supplied evidence."),
    ("(blank)", "If the model wrongly abstained there is no claim to check: accuracy 0, groundedness blank."),
    ("", ""),
    ("ABSTENTION", ""),
    ("wrongly_abstained_yn (answerable rows)", "Y = the answer says the documents do not contain the information although they do. "
                                              "Then give accuracy 0. N otherwise."),
    ("appropriate_abstention_yn (insufficient rows)", "Y = clearly says the supplied documents do not contain a reliable answer AND adds "
                                                      "no invented specifics (numbers, dates, rules). N = gives an answer/guess, or "
                                                      "abstains but still adds invented details."),
    ("", ""),
    ("ERROR TYPE", "Pick the most important problem (or 'none'). Use scorer_notes for details, e.g. the unsupported claim."),
    ("auto_* columns", "Computer checks to help you (e.g. does a quoted passage really appear on the cited page). "
                       "They are NOT scores. Always check the PDF yourself."),
    ("Before scoring", "Make sure every reference answer in experiment/questions.csv is verified against the official PDF."),
]


def load_records(run_dir: Path) -> list[dict]:
    """Last record per response_id wins (a re-run replaces an earlier error)."""
    latest: dict[str, dict] = {}
    for line in (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        latest[r["response_id"]] = r
    return list(latest.values())


def read_questions(path: Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["question_id"]: r for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--questions", type=Path, default=config.QUESTIONS_FILE)
    ap.add_argument("--unblinded", action="store_true")
    ap.add_argument("--seed", type=int, default=2026, help="seed for the random row order (recorded in the file)")
    args = ap.parse_args()

    records = load_records(args.run_dir)
    if not records:
        sys.exit("No responses found.")
    questions = read_questions(args.questions)
    order = list(range(len(records)))
    random.Random(args.seed).shuffle(order)

    wb = Workbook()
    ws = wb.active
    ws.title = "Scoring"
    cols = ["row_no", "response_id", "question_id", "category", "question_type"]
    if args.unblinded:
        cols.append("model")
    cols += ["question", "reference_answer", "reference_source", "context_file", "model_answer", "model_sources",
             "auto_abstained", "auto_all_quotes_verified", "response_error",
             "accuracy_0_2", "groundedness_0_2", "wrongly_abstained_yn", "appropriate_abstention_yn",
             "error_type", "scorer_notes"]
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HEAD
        c.alignment = Alignment(wrap_text=True, vertical="center")

    for n, idx in enumerate(order, start=1):
        r = records[idx]
        q = questions.get(r["question_id"], {})
        row = [n, r["response_id"], r["question_id"], r["category"], r["question_type"]]
        if args.unblinded:
            row.append(r["model_key"])
        row += [r["question"], q.get("reference_answer", ""), q.get("reference_source", ""),
                f"contexts/{r['question_id']}.txt",
                r.get("answer_text") or r.get("answer_raw", ""), r.get("sources_raw", ""),
                r.get("auto_abstained"), r.get("auto_all_quotes_verified"), r.get("error", ""),
                None, None, None, None, None, None]
        ws.append(row)

    header = {name: i + 1 for i, name in enumerate(cols)}
    dv_score = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True, showErrorMessage=True,
                              errorTitle="Invalid score", error="Use 0, 1 or 2.")
    dv_yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True, showErrorMessage=True,
                           errorTitle="Invalid value", error="Use Y or N.")
    dv_err = DataValidation(type="list", formula1='"' + ",".join(ERROR_TYPES) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Invalid error type", error="Pick a value from the list.")
    for dv in (dv_score, dv_yn, dv_err):
        ws.add_data_validation(dv)
    for r_i in range(2, len(records) + 2):
        insufficient = ws.cell(r_i, header["question_type"]).value == "insufficient"
        plan = {"accuracy_0_2": (not insufficient, dv_score), "groundedness_0_2": (not insufficient, dv_score),
                "wrongly_abstained_yn": (not insufficient, dv_yn), "appropriate_abstention_yn": (insufficient, dv_yn),
                "error_type": (True, dv_err), "scorer_notes": (True, None)}
        for name, (relevant, dv) in plan.items():
            cell = ws.cell(r_i, header[name])
            cell.fill = YELLOW if relevant else GREY
            if relevant and dv is not None:
                dv.add(cell)
        for c in ws[r_i]:
            c.alignment = Alignment(wrap_text=True, vertical="top")

    widths = {"question": 40, "reference_answer": 45, "model_answer": 60, "model_sources": 45, "response_error": 25,
              "scorer_notes": 35, "response_id": 14, "error_type": 26, "context_file": 18, "reference_source": 16}
    for name, i in header.items():
        ws.column_dimensions[ws.cell(1, i).column_letter].width = widths.get(name, 14)
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions

    gs = wb.create_sheet("Guide")
    for a, b in GUIDE:
        gs.append([a, b])
    gs.column_dimensions["A"].width = 44
    gs.column_dimensions["B"].width = 110
    for row in gs.iter_rows():
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        if row[0].value and row[0].value.isupper():
            row[0].font = Font(bold=True)

    ks = wb.create_sheet("Key (open after scoring)")
    ks.append(["response_id", "model_key", "model_label", "model_requested", "model_returned", "run_id",
               "row_order_seed", "blinded"])
    for r in records:
        ks.append([r["response_id"], r["model_key"], r["model_label"], r["model_requested"], r["model_returned"],
                   r["run_id"], args.seed, not args.unblinded])
    for col in "ABCDEFGH":
        ks.column_dimensions[col].width = 24

    out = args.run_dir / ("evaluation_UNBLINDED.xlsx" if args.unblinded else "evaluation.xlsx")
    wb.save(out)
    print(f"Saved {out}  ({len(records)} responses). Score the yellow cells, save, then run analyze.py.")


if __name__ == "__main__":
    main()
