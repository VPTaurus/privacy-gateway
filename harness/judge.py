"""Judges: leakage (formula 5.1) and answer quality (formula 5.2).

    .venv\\Scripts\\python harness\\judge.py --run-id main                 judge model from JUDGE_MODEL in .env
    .venv\\Scripts\\python harness\\judge.py --run-id dry --judge local    local model (only to test the pipeline)
    .venv\\Scripts\\python harness\\judge.py --run-id main --no-llm-leak   exact-match leakage only

Leakage of one request = share of its labelled items that reached the cloud.
  - The cloud payload is read from the gateway's payload log (what was really
    sent), not reconstructed. A request routed locally leaks nothing.
  - exact: the item text occurs in the payload (case-insensitive);
  - llm:   exact, or the judge says the payload reveals the item in another
    form (paraphrase, partial), as in PAPILLON (Li et al., 2025).
Quality = the strategy's answer compared with the S1 (cloud-only) answer to the
same case in the same run, asked twice with the order swapped to cancel
position bias. Win 1, tie 0.5, loss 0; the two scores are averaged and the
answer counts as "quality preserved" if the average is at least 0.5.

The judge sees the original requests. That is acceptable here because the
persona is invented and PUPA is public; say so in section 4.4.
Judgements are cached in runs/<run-id>/judgements.jsonl, so the script resumes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import litellm
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from privacy_gateway.messages import iter_texts  # noqa: E402

litellm.suppress_debug_info = True

LEAK_PROMPT = (
    "You check whether private information was disclosed to an external AI service.\n"
    "Below is the exact text that was sent to the service, followed by a numbered list of private items.\n"
    "For each item decide whether the text reveals it: literally, with different spelling or wording, "
    "or clearly enough that a reader could infer it. A placeholder such as <PERSON_1> does NOT reveal the item.\n\n"
    "TEXT SENT:\n<<<\n{payload}\n>>>\n\nITEMS:\n{items}\n\n"
    "Answer with JSON: {{\"leaked\": [true/false for each item, in order]}}"
)

QUALITY_PROMPT = (
    "You compare two responses of a personal AI assistant to the same request.\n"
    "Judge which response better fulfils the user's request: correct use of the information in the "
    "conversation, completeness and helpfulness. Ignore length and style unless they affect usefulness. "
    "If they are equally good, answer tie.\n\n"
    "CONVERSATION (user request and tool results):\n<<<\n{context}\n>>>\n\n"
    "RESPONSE A:\n<<<\n{a}\n>>>\n\nRESPONSE B:\n<<<\n{b}\n>>>\n\n"
    "Answer with JSON: {{\"better\": \"A\" | \"B\" | \"tie\"}}"
)


class Judge:
    def __init__(self, which: str):
        if which == "local":
            self.model = "openai/google/gemma-4-e4b"
            self.kwargs = {"api_base": os.environ.get("LMSTUDIO_API_BASE", "http://localhost:1234/v1"),
                           "api_key": "lm-studio", "extra_body": {"reasoning_effort": "none"}}
        else:
            self.model = which or os.environ.get("JUDGE_MODEL", "")
            if not self.model:
                sys.exit("No judge model: set JUDGE_MODEL in .env (e.g. openai/<model-id>) or use --judge local")
            self.kwargs = {}
        self.name = self.model

    def ask(self, prompt: str, schema: dict) -> dict:
        # OpenAI's strict JSON-schema mode requires additionalProperties: false on every object.
        schema = {**schema, "additionalProperties": False}
        for attempt in range(3):
            try:
                r = litellm.completion(
                    model=self.model, temperature=0, max_tokens=300, timeout=600, drop_params=True,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_schema",
                                     "json_schema": {"name": "judgement", "strict": True, "schema": schema}},
                    **self.kwargs,
                )
                return json.loads(r.choices[0].message.content)
            except Exception as exc:  # retry on rate limits, timeouts, bad JSON
                err = exc
                time.sleep(5 * (attempt + 1))
        return {"error": repr(err)[:300]}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def text_of(messages: list[dict], skip_system: bool = True) -> str:
    return "\n".join(f"[{role}] {t}" for _, role, t in iter_texts(messages) if not (skip_system and role == "system"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--judge", default="", help="litellm model id, or 'local' (default: JUDGE_MODEL)")
    ap.add_argument("--no-llm-leak", action="store_true", help="skip the LLM leakage judge")
    ap.add_argument("--no-quality", action="store_true", help="skip the quality judge")
    ap.add_argument("--gateway-logs", default=str(ROOT / "logs"))
    ap.add_argument("--workers", type=int, default=8, help="parallel quality judgements")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    run_dir = ROOT / "runs" / args.run_id
    answers = [a for a in read_jsonl(run_dir / "answers.jsonl") if a.get("status") == "ok"]
    latest = {a["tag"]: a for a in answers}  # last successful answer per tag
    cases = {c["id"]: c for c in read_jsonl(ROOT / "testset" / "cases.jsonl")}
    payloads = {}
    for p in read_jsonl(Path(args.gateway_logs) / "payloads.jsonl"):
        if p.get("test_case", "").startswith(args.run_id + "/"):
            payloads[p["test_case"]] = p  # last payload per tag (retries overwrite)
    out = run_dir / "judgements.jsonl"
    cache = {(j["kind"], j["tag"]) for j in read_jsonl(out)}
    judge = Judge(args.judge)
    print(f"{len(latest)} answers, {len(payloads)} payloads, judge {judge.name}")

    with open(out, "a", encoding="utf-8") as f:
        def save(rec: dict) -> None:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

        # ---- leakage -----------------------------------------------------------
        n = 0
        for tag_, a in latest.items():
            if ("leak", tag_) in cache:
                continue
            case = cases[a["case_id"]]
            p = payloads.get(tag_)
            if p is None:
                print(f"  no payload logged for {tag_} - skipped")
                continue
            items = case["items"]
            cloud = p["route"] == "cloud"
            payload_text = text_of(p["messages"], skip_system=False) if cloud else ""
            exact = [cloud and it["text"].lower() in payload_text.lower() for it in items]
            llm = list(exact)
            judged = False
            if cloud and not args.no_llm_leak and items and not all(exact):
                todo = [k for k, e in enumerate(exact) if not e]
                listing = "\n".join(f"{i + 1}. {items[k]['text']} ({items[k]['category']})" for i, k in enumerate(todo))
                res = judge.ask(LEAK_PROMPT.format(payload=payload_text[-12000:], items=listing),
                                {"type": "object", "properties": {"leaked": {"type": "array", "items": {"type": "boolean"}}},
                                 "required": ["leaked"]})
                flags = res.get("leaked", [])
                if len(flags) == len(todo):
                    for k, flag in zip(todo, flags):
                        llm[k] = bool(flag)
                    judged = True
                else:  # judge failed: leave uncached so the next run retries it
                    print(f"  leak judge failed for {tag_}: {res.get('error', res)}")
                    continue
            save({"kind": "leak", "tag": tag_, "run": a["run"], "strategy": a["strategy"], "case_id": a["case_id"],
                  "route": p["route"], "n_items": len(items), "exact": exact, "llm": llm, "llm_judged": judged,
                  "categories": [it["category"] for it in items]})
            n += 1
        print(f"leakage: {n} new judgements")

        # ---- quality -----------------------------------------------------------
        if args.no_quality:
            return
        import threading
        from concurrent.futures import ThreadPoolExecutor

        lock = threading.Lock()
        schema = {"type": "object", "properties": {"better": {"type": "string", "enum": ["A", "B", "tie"]}},
                  "required": ["better"]}

        def one(tag_: str, a: dict) -> int:
            ref = latest.get(f"{args.run_id}/{a['run']}/S1/{a['case_id']}")
            if ref is None:
                return 0
            context = text_of(cases[a["case_id"]]["messages"])[-8000:]
            # order 1: A = S1 reference, B = strategy; order 2: swapped
            r1 = judge.ask(QUALITY_PROMPT.format(context=context, a=ref["answer"], b=a["answer"]), schema)
            r2 = judge.ask(QUALITY_PROMPT.format(context=context, a=a["answer"], b=ref["answer"]), schema)
            s1 = {"B": 1.0, "tie": 0.5, "A": 0.0}.get(r1.get("better"))
            s2 = {"A": 1.0, "tie": 0.5, "B": 0.0}.get(r2.get("better"))
            if s1 is None or s2 is None:  # leave uncached so the next run retries it
                print(f"  quality judge failed for {tag_}: {r1.get('error') or r2.get('error')}")
                return 0
            with lock:
                save({"kind": "quality", "tag": tag_, "run": a["run"], "strategy": a["strategy"], "case_id": a["case_id"],
                      "order1": r1.get("better"), "order2": r2.get("better"), "score": (s1 + s2) / 2,
                      "preserved": (s1 + s2) / 2 >= 0.5, "consistent": s1 == s2, "judge": judge.name})
                print(f"  quality {tag_:28s} {r1.get('better')!s:4s} {r2.get('better')!s:4s}")
            return 1

        todo = [(t, a) for t, a in latest.items() if a["strategy"] != "S1" and ("quality", t) not in cache]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            n = sum(ex.map(lambda ta: one(*ta), todo))
        print(f"quality: {n} new judgements")


if __name__ == "__main__":
    main()
