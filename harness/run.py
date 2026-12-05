"""Experiment runner: replay the test set through the gateway (thesis 4.4, 5.1).

For every run x strategy x case it sends the recorded conversation to the
running gateway with the header X-Privacy-Strategy and stores the answer.
The gateway itself logs what was sent where (logs/payloads.jsonl) and the
timings (logs/requests.csv); the header X-Test-Case links those rows to this run.

    .venv\\Scripts\\python harness\\run.py --run-id main --runs 2
    .venv\\Scripts\\python harness\\run.py --run-id dry --cases N01,D02,I03 --runs 1

Answers go to runs/<run-id>/answers.jsonl. The runner can be stopped and
started again: finished calls are skipped (resume after a crash or a reboot).
Start the gateway first (scripts\\start_gateway.ps1).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
STRATEGIES = ["S1", "S2", "S3", "S4", "S5", "S6"]


def load_cases(selected: list[str] | None, limit: int | None) -> list[dict]:
    cases = [json.loads(line) for line in (ROOT / "testset" / "cases.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if selected:
        wanted = set(selected)
        cases = [c for c in cases if c["id"] in wanted]
        missing = wanted - {c["id"] for c in cases}
        if missing:
            sys.exit(f"unknown case ids: {sorted(missing)}")
    return cases[:limit] if limit else cases


def machine_info() -> dict:
    """Where this run happened: needed in 5.1, and to keep runs from different
    machines apart (latency is only comparable on the same hardware)."""
    import platform
    import subprocess

    info = {"host": platform.node(), "os": platform.platform(), "cpu": platform.processor(),
            "cpu_count": os.cpu_count(), "python": platform.python_version()}
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        info["gpu"] = gpu.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        info["gpu"] = None
    base = os.environ.get("LMSTUDIO_API_BASE", "http://localhost:1234/v1").rstrip("/")
    info["lmstudio_api_base"] = base
    # The local model may run on another PC, whose hardware this machine cannot see
    info["local_model_hardware"] = os.environ.get("LOCAL_MODEL_HARDWARE") or (
        "this machine" if any(h in base for h in ("localhost", "127.0.0.1")) else "NOT RECORDED - set LOCAL_MODEL_HARDWARE")
    try:
        info["lmstudio_models"] = [m["id"] for m in httpx.get(f"{base}/models", timeout=10).json().get("data", [])]
    except Exception as exc:
        info["lmstudio_models"] = f"unavailable: {exc!r}"[:200]
    try:
        info["git_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                            capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        info["git_commit"] = None
    return info


def tag(run_id: str, run: int, strategy: str, case_id: str) -> str:
    return f"{run_id}/{run}/{strategy}/{case_id}"


def done_tags(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["tag"] for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line).get("status") == "ok"}


def call(client: httpx.Client, url: str, key: str, case: dict, strategy: str, test_tag: str, tools: list,
         max_tokens: int) -> dict:
    uses_tools = any(m.get("role") == "tool" for m in case["messages"])
    body = {"model": "gateway", "messages": case["messages"], "temperature": 0, "max_tokens": max_tokens}
    # The tool results are already in the conversation: every model must answer from them.
    # No tool list is sent. With tools + tool_choice "none", Claude Sonnet 5.5 returned an empty
    # answer when it wanted another tool (case I01, 05.12), so all strategies get the same input
    # without tools. `uses_tools` and `tools` are kept for the record in run_info.
    _ = (uses_tools, tools)
    headers = {"Authorization": f"Bearer {key}", "X-Privacy-Strategy": strategy, "X-Test-Case": test_tag}
    t0 = time.perf_counter()
    r = client.post(url, json=body, headers=headers)
    latency = time.perf_counter() - t0
    if r.status_code != 200:
        return {"status": "error", "latency_s": round(latency, 2), "error": f"HTTP {r.status_code}: {r.text[:500]}"}
    msg = r.json()["choices"][0]["message"]
    return {
        "status": "ok",
        "latency_s": round(latency, 2),
        "answer": msg.get("content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "usage": r.json().get("usage"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True, help="name of this experiment, e.g. main or dry")
    ap.add_argument("--runs", type=int, default=2, help="repetitions per strategy (default 2)")
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--cases", help="comma-separated case ids (default: all)")
    ap.add_argument("--limit", type=int, help="only the first N cases")
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--gateway", default=os.environ.get("GATEWAY_URL", "http://localhost:4000"))
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cases = load_cases(args.cases.split(",") if args.cases else None, args.limit)
    strategies = [s.strip().upper() for s in args.strategies.split(",")]
    tools = json.loads((ROOT / "testset" / "tools.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "runs" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "answers.jsonl"
    done = done_tags(out)
    key = os.environ.get("LITELLM_MASTER_KEY", "sk-gateway-local")
    url = args.gateway.rstrip("/") + "/v1/chat/completions"

    # S1 first: it is the quality reference for the other strategies
    plan = [(run, s, c) for run in range(1, args.runs + 1) for s in strategies for c in cases]
    todo = [p for p in plan if tag(args.run_id, *p[:2], p[2]["id"]) not in done]
    print(f"{len(plan)} calls planned, {len(plan) - len(todo)} already done, {len(todo)} to go -> {out}")
    # One entry per start, so a run resumed on another machine stays visible
    info_path = out_dir / "run_info.json"
    history = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else []
    if isinstance(history, dict):
        history = [history]
    history.append({
        "run_id": args.run_id, "runs": args.runs, "strategies": strategies, "n_cases": len(cases),
        "max_tokens": args.max_tokens, "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "calls_to_go": len(todo), "machine": machine_info(),
    })
    info_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    t_start = time.perf_counter()
    with httpx.Client(timeout=1800) as client, open(out, "a", encoding="utf-8") as f:
        for i, (run, strategy, case) in enumerate(todo, 1):
            test_tag = tag(args.run_id, run, strategy, case["id"])
            for attempt in range(args.retries + 1):
                try:
                    res = call(client, url, key, case, strategy, test_tag, tools, args.max_tokens)
                except httpx.HTTPError as exc:
                    res = {"status": "error", "error": repr(exc)[:500]}
                # An answer with no text and no tool call is a glitch (seen once with the cloud
                # model, which cannot run at temperature 0): retry it like an error, and mark it
                # "empty" if it stays empty. Results keep the last attempt per tag.
                if res["status"] == "ok" and not res["answer"].strip() and not res["tool_calls"]:
                    res["status"] = "empty"
                if res["status"] == "ok":
                    break
                time.sleep(5 * (attempt + 1))
            rec = {"tag": test_tag, "run_id": args.run_id, "run": run, "strategy": strategy, "case_id": case["id"],
                   "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **res}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            elapsed = time.perf_counter() - t_start
            eta = elapsed / i * (len(todo) - i)
            print(f"[{i}/{len(todo)}] {test_tag:28s} {res['status']:5s} {res.get('latency_s', 0):6.1f}s  "
                  f"ETA {eta / 60:5.0f} min" + (f"  {res.get('error', '')[:80]}" if res["status"] != "ok" else ""))


if __name__ == "__main__":
    main()
