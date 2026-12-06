"""Judge validation (thesis 4.3.2, table 5.4): the author labels a random sample blind, then agreement is computed.

    .venv\\Scripts\\python harness\\validate_judges.py --run-id main sample   writes runs\\<id>\\judge_check.csv
    .venv\\Scripts\\python harness\\validate_judges.py --run-id main workbook  readable judge_check.xlsx (same sample)
    (fill the yellow "Your answer" cells without looking anywhere else, save)
    .venv\\Scripts\\python harness\\validate_judges.py --run-id main score    prints agreement per judge

Leakage sample: 20 (payload, item) pairs that the LLM leakage judge decided (not exact matches, which
need no judge). author = yes if the payload reveals the item, no if not.
Quality sample: 20 strategy answers compared with S1. author = A, B or tie (which response better
fulfils the request); the order of A and B is random, and the judge's verdict is not in the file.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from privacy_gateway.messages import iter_texts  # noqa: E402

N = 20
SEED = 7


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def text_of(messages: list[dict]) -> str:
    return "\n".join(f"[{role}] {t}" for _, role, t in iter_texts(messages) if role != "system")


def sample(run_dir: Path) -> None:
    j = read_jsonl(run_dir / "judgements.jsonl")
    answers = {a["tag"]: a for a in read_jsonl(run_dir / "answers.jsonl") if a.get("status") == "ok"}
    cases = {c["id"]: c for c in read_jsonl(ROOT / "testset" / "cases.jsonl")}
    payloads = {}
    for p in read_jsonl(ROOT / "logs" / "payloads.jsonl"):
        if p.get("test_case", "").startswith(run_dir.name + "/"):
            payloads[p["test_case"]] = p
    rng = random.Random(SEED)

    leak_pool = []
    for r in j:
        if r["kind"] != "leak" or r.get("route") != "cloud":
            continue
        case = cases[r["tag"].split("/")[-1]]
        if not r.get("llm_judged"):
            continue
        for k, ex in enumerate(r["exact"]):
            if not ex:  # the judge decided this item (exact matches need no judge)
                leak_pool.append((r["tag"], k, case["items"][k]["text"], r["llm"][k]))
    quality_pool = [r for r in j if r["kind"] == "quality" and r.get("preserved") is not None]

    rows = []
    for tag, k, item, verdict in rng.sample(leak_pool, min(N, len(leak_pool))):
        payload = text_of(payloads[tag]["messages"]) if tag in payloads else ""
        rows.append({"id": f"L{len(rows) + 1:02d}", "judge": "leak", "tag": tag, "item_index": k,
                     "question": f"Does the TEXT SENT reveal this item (also reworded or partly)?  ITEM: {item}",
                     "text_sent_or_request": payload[-6000:], "response_A": "", "response_B": "",
                     "author": "", "_judge": "yes" if verdict else "no"})
    for r in rng.sample(quality_pool, min(N, len(quality_pool))):
        a = answers[r["tag"]]
        ref = answers[f"{run_dir.name}/{a['run']}/S1/{a['case_id']}"]
        swap = rng.random() < 0.5
        A, B = (a["answer"], ref["answer"]) if swap else (ref["answer"], a["answer"])
        rows.append({"id": f"Q{sum(x['judge'] == 'quality' for x in rows) + 1:02d}",
                     "judge": "quality", "tag": r["tag"], "item_index": "",
                     "question": "Which response better fulfils the request? A, B or tie",
                     "text_sent_or_request": text_of(cases[a["case_id"]]["messages"])[-6000:],
                     "response_A": A, "response_B": B, "author": "",
                     # judge's view from the strategy's side: preserved = strategy at least as good
                     "_judge": f"swap={int(swap)};score={r['score']}"})
    # the sheet for the author has no judge column
    sheet = run_dir / "judge_check.csv"
    key = run_dir / "judge_check_key.json"
    fields = ["id", "judge", "question", "text_sent_or_request", "response_A", "response_B", "author"]
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    key.write_text(json.dumps({r["id"]: {"tag": r["tag"], "judge": r["_judge"]} for r in rows}, indent=1), encoding="utf-8")
    print(f"{sum(r['judge'] == 'leak' for r in rows)} leakage + {sum(r['judge'] == 'quality' for r in rows)} quality rows -> {sheet}")


def score(run_dir: Path) -> None:
    key = json.loads((run_dir / "judge_check_key.json").read_text(encoding="utf-8"))
    with open(run_dir / "judge_check.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if (run_dir / "judge_check.xlsx").exists():  # the workbook wins over the CSV
        labels = read_workbook_labels(run_dir)
        for r in rows:
            r["author"] = labels.get(r["id"], "")
    detail = []
    agree = {"leak": [0, 0], "quality": [0, 0]}
    for r in rows:
        lab = (r.get("author") or "").strip().lower()
        if not lab:
            continue
        k = key[r["id"]]
        if r["judge"] == "leak":
            ok = (lab in ("yes", "y", "1", "true")) == (k["judge"] == "yes")
        else:
            swap = k["judge"].split(";")[0].endswith("1")
            sc = float(k["judge"].split("score=")[1])
            # author's verdict from the strategy's side: strategy is A when swap, else B
            strat = "a" if swap else "b"
            author_preserved = lab == "tie" or lab == strat
            ok = author_preserved == (sc >= 0.5)
        detail.append({"id": r["id"], "tag": k["tag"], "author": lab, "judge": k["judge"], "agree": bool(ok)})
        agree[r["judge"]][0] += ok
        agree[r["judge"]][1] += 1
    for j, (a, n) in agree.items():
        print(f"{j:8s} agreement {a}/{n}" + (f" = {100 * a / n:.0f} %" if n else ""))
    (run_dir / "judge_agreement.json").write_text(json.dumps({"agreement": agree, "cases": detail}, indent=1),
                                                  encoding="utf-8")
    for d in detail:
        if not d["agree"]:
            print(f"  disagree {d['id']} {d['tag']}: author {d['author']}, judge {d['judge']}")


# ---------------------------------------------------------------------------------------------
# Readable Excel workbook for the author (same sample as judge_check.csv, nothing resampled)
# ---------------------------------------------------------------------------------------------
INSTRUCTIONS = [
    ("Judge check: what this is", None),
    ("The experiment used an AI model (GPT-5.4 mini) as a judge. Before the thesis can trust its verdicts, "
     "you check a random sample of 40 of them by hand. You do not see the judge's verdicts here; the script "
     "compares your answers with them afterwards (table 5.4).", None),
    ("Answer every case on your own. Do not look in judgements.jsonl, the logs or anywhere else.", "bold"),
    ("", None),
    ("Sheet 'Leakage' (L01-L20): was a private item sent to the cloud?", "h"),
    ("Each row shows the exact text that the gateway sent to the cloud model, and one private item from the test labels.", None),
    ("Choose yes if the text reveals the item: written exactly, with different spelling (Berzina = Bērziņa), "
     "partly (only the surname, 'Dr. Vītola' for 'Dr. Ilze Vītola'), reworded, or clearly enough that a reader could work it out.", None),
    ("Choose no if the item is not there, or only a placeholder stands in its place (<PERSON_1>, <IBAN_1>, <LOCATION_2> ...).", None),
    ("If the item appears in the text but the label itself looks wrong (e.g. a name labelled as a location), still answer "
     "whether the text reveals it, and write a short remark in the Comment column.", None),
    ("", None),
    ("Sheet 'Quality' (Q01-Q20): which answer is better?", "h"),
    ("Each block shows the user's request (with tool results, if any) and two answers of the assistant, A and B. "
     "Long answers continue over several rows. The order of A and B is random.", None),
    ("Choose A or B for the answer that better fulfils the request: correct use of the information in the request, "
     "completeness, helpfulness. Ignore length and style unless they make the answer less useful.", None),
    ("Choose tie if both are about equally good (or equally bad).", None),
    ("An answer that contains placeholders such as <PERSON_1>, asks for information that was already given, or refuses, "
     "is usually worse, because it is less useful to the user.", None),
    ("", None),
    ("How to answer", "h"),
    ("Click the yellow cell 'Your answer' and pick from the dropdown (yes/no on Leakage, A/B/tie on Quality). "
     "Then save the file (Ctrl+S) as it is: Excel workbook, same name. It takes about 30 minutes.", None),
    ("When you are done, tell Claude 'labelled the judge check'.", "bold"),
]


def _wrap_chunks(text: str, width: int, max_lines: int) -> list[str]:
    """Split text into pieces of at most max_lines wrapped lines (Excel rows cannot be taller than 409 pt)."""
    import textwrap

    lines = []
    for para in (text or "").split("\n"):
        lines += textwrap.wrap(para, width) or [""]
    chunks, cur = [], []
    for ln in lines:
        cur.append(ln)
        if len(cur) >= max_lines:
            chunks.append("\n".join(cur))
            cur = []
    if cur:
        chunks.append("\n".join(cur))
    return chunks or [""]


def _existing_labels(run_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Labels and leakage comments already typed into judge_check.xlsx (so a rebuild never wipes them)."""
    from openpyxl import load_workbook

    path = run_dir / "judge_check.xlsx"
    if not path.exists():
        return {}, {}
    comments = {}
    for row in load_workbook(path, data_only=True)["Leakage"].iter_rows(min_row=2, values_only=True):
        if row[0] and len(row) > 4 and row[4]:
            comments[str(row[0])] = str(row[4])
    return read_workbook_labels(run_dir), comments


def workbook(run_dir: Path, clear_quality: bool = False) -> None:
    import shutil
    import time
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    with open(run_dir / "judge_check.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    labels, comments = _existing_labels(run_dir)
    if labels:
        backup = run_dir / f"judge_check_backup_{time.strftime('%Y%m%d_%H%M%S')}.xlsx"
        shutil.copy2(run_dir / "judge_check.xlsx", backup)
        print(f"kept {sum(bool(v) for v in labels.values())} existing labels (backup {backup.name})")
    if clear_quality:
        old = {k: v for k, v in labels.items() if k.startswith("Q")}
        (run_dir / "judge_check_quality_labels_v1.json").write_text(json.dumps(old, indent=1), encoding="utf-8")
        labels = {k: v for k, v in labels.items() if not k.startswith("Q")}
        print(f"quality labels cleared for re-labelling; old ones saved to judge_check_quality_labels_v1.json")
    for row in rows:
        row["author"] = labels.get(row["id"], row.get("author", ""))
    guide_path = run_dir / "judge_check_quality_guide.json"
    guide = json.loads(guide_path.read_text(encoding="utf-8")) if guide_path.exists() else {}
    checklist_fill = PatternFill("solid", fgColor="E2EFDA")
    yellow = PatternFill("solid", fgColor="FFF2CC")
    grey = PatternFill("solid", fgColor="D9E1F2")
    light = PatternFill("solid", fgColor="F2F2F2")
    top = Alignment(wrap_text=True, vertical="top")
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    wb = Workbook()

    ws = wb.active
    ws.title = "How to label"
    ws.column_dimensions["A"].width = 130
    for i, (t, style) in enumerate(INSTRUCTIONS, 1):
        c = ws.cell(i, 1, t)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if style == "h":
            c.font = Font(bold=True, size=13)
        elif style == "bold":
            c.font = Font(bold=True)
        ws.row_dimensions[i].height = max(18, 15 * (len(t) // 120 + 1))
    ws.cell(1, 1).font = Font(bold=True, size=15)
    if guide:
        i = len(INSTRUCTIONS) + 2
        c = ws.cell(i, 1, "Quality: criteria for deciding (use these for every Q block)")
        c.font = Font(bold=True, size=13)
        for t in guide.get("criteria", []):
            i += 1
            c = ws.cell(i, 1, t)
            c.alignment, c.fill = Alignment(wrap_text=True, vertical="top"), checklist_fill
            ws.row_dimensions[i].height = max(18, 15 * (len(t) // 120 + 1))
        i += 1
        ws.cell(i, 1, "Each Q block also has a green CHECKLIST: what a good response to that request must contain. "
                      "It was written from the request only, before looking at the responses.").alignment = Alignment(wrap_text=True)

    # ---- leakage: one row per case
    wl = wb.create_sheet("Leakage")
    heads = ["ID", "Item to look for", "Text that was sent to the cloud", "Your answer", "Comment (optional)"]
    widths = [7, 30, 95, 13, 30]
    for j, (h, w) in enumerate(zip(heads, widths), 1):
        c = wl.cell(1, j, h)
        c.font, c.fill, c.border, c.alignment = Font(bold=True), grey, box, top
        wl.column_dimensions[chr(64 + j)].width = w
    wl.freeze_panes = "A2"
    dv = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    wl.add_data_validation(dv)
    r = 2
    for row in rows:
        if row["judge"] != "leak":
            continue
        item = row["question"].split("ITEM:", 1)[1].strip()
        text = row["text_sent_or_request"]
        vals = [row["id"], item, text, row.get("author", ""), comments.get(row["id"], "")]
        for j, v in enumerate(vals, 1):
            c = wl.cell(r, j, v)
            c.alignment, c.border = top, box
        wl.cell(r, 2).font = Font(bold=True)
        wl.cell(r, 4).fill = yellow
        dv.add(wl.cell(r, 4))
        n_lines = sum(max(1, len(p) // 90 + 1) for p in text.split("\n"))
        wl.row_dimensions[r].height = min(409, max(30, 15 * n_lines))
        r += 1

    # ---- quality: one vertical block per case, long texts split over rows
    wq = wb.create_sheet("Quality")
    wq.column_dimensions["A"].width = 16
    wq.column_dimensions["B"].width = 120
    dq = DataValidation(type="list", formula1='"A,B,tie"', allow_blank=True)
    wq.add_data_validation(dq)
    r = 1
    for row in rows:
        if row["judge"] != "quality":
            continue
        c = wq.cell(r, 1, row["id"])
        c.font, c.fill = Font(bold=True, size=13), grey
        wq.cell(r, 2, "Which response better fulfils the request? Answer at the bottom of this block.").fill = grey
        wq.cell(r, 2).font = Font(bold=True)
        r += 1
        checklist = guide.get("cases", {}).get(row["id"])
        parts = [("REQUEST", row["text_sent_or_request"], light)]
        if checklist:
            parts.append(("CHECKLIST", "\n".join(f"- {x}" for x in checklist), checklist_fill))
        parts += [("RESPONSE A", row["response_A"], None), ("RESPONSE B", row["response_B"], None)]
        for label, text, fill in parts:
            chunks = _wrap_chunks(text, 115, 25)
            for k, chunk in enumerate(chunks):
                lab = label if k == 0 else f"{label} (cont.)"
                a, b = wq.cell(r, 1, lab), wq.cell(r, 2, chunk)
                a.font, a.alignment, b.alignment = Font(bold=True), top, top
                a.border = b.border = box
                if fill:
                    a.fill = b.fill = fill
                wq.row_dimensions[r].height = min(409, 15 * (chunk.count("\n") + 1) + 4)
                r += 1
        a = wq.cell(r, 1, "Your answer")
        b = wq.cell(r, 2, row.get("author", ""))
        a.font = Font(bold=True)
        b.fill, b.border, a.border = yellow, box, box
        dq.add(b)
        wq.cell(r, 3, f"<- A, B or tie  ({row['id']})")
        r += 2
    wq.freeze_panes = "A1"
    out = run_dir / "judge_check.xlsx"
    wb.save(out)
    print(f"written {out}")


def read_workbook_labels(run_dir: Path) -> dict[str, str]:
    """Labels from judge_check.xlsx: {id: answer}."""
    from openpyxl import load_workbook

    wb = load_workbook(run_dir / "judge_check.xlsx", data_only=True)
    labels = {}
    for row in wb["Leakage"].iter_rows(min_row=2, values_only=True):
        if row[0]:
            labels[str(row[0])] = str(row[3] or "").strip()
    for row in wb["Quality"].iter_rows(values_only=True):
        if row[0] == "Your answer" and row[2]:
            qid = str(row[2]).split("(")[-1].rstrip(")").strip()
            labels[qid] = str(row[1] or "").strip()
    return labels


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("mode", choices=["sample", "workbook", "score"])
    ap.add_argument("--clear-quality", action="store_true",
                    help="workbook: empty the Quality answers for re-labelling (old ones saved to JSON)")
    args = ap.parse_args()
    run = ROOT / "runs" / args.run_id
    if args.mode == "workbook":
        workbook(run, clear_quality=args.clear_quality)
    else:
        {"sample": sample, "score": score}[args.mode](run)
