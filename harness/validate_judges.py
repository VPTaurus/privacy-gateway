"""Judge validation (thesis 4.3.2, table 5.4): the author labels a random sample blind, then agreement is computed.

    .venv\\Scripts\\python harness\\validate_judges.py --run-id main sample   writes runs\\<id>\\judge_check.csv
    (open the CSV in Excel, fill the column "author" without looking anywhere else, save as CSV UTF-8)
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
        agree[r["judge"]][0] += ok
        agree[r["judge"]][1] += 1
    for j, (a, n) in agree.items():
        print(f"{j:8s} agreement {a}/{n}" + (f" = {100 * a / n:.0f} %" if n else ""))
    (run_dir / "judge_agreement.json").write_text(json.dumps(agree), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("mode", choices=["sample", "score"])
    args = ap.parse_args()
    run = ROOT / "runs" / args.run_id
    sample(run) if args.mode == "sample" else score(run)
