"""End-to-end smoke test: one request per strategy through the running gateway.

Start the gateway first (scripts\\start_gateway.ps1 -Dev), then:
    .venv\\Scripts\\python scripts\\smoke_gateway.py [S1 S2 ...] [--stream]
Prints the route chosen and the answer; details are in logs\\requests.csv
and logs\\payloads.jsonl.
"""

import json
import os
import sys
import time

import httpx
from dotenv import load_dotenv

load_dotenv()
URL = os.environ.get("GATEWAY_URL", "http://localhost:4000") + "/v1/chat/completions"
KEY = os.environ.get("LITELLM_MASTER_KEY", "sk-gateway-local")

# A small agent-style conversation: the personal data sits in a tool result.
MESSAGES = [
    {"role": "system", "content": "You are a helpful personal assistant. Answer briefly."},
    {"role": "user", "content": "Draft a short reply to the latest e-mail in my inbox."},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "read_inbox", "arguments": "{\"limit\": 1}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content":
        "From: Anna Berzina <anna.berzina@example.com>\nSubject: Saturday\n"
        "Hi! Are we still meeting on Saturday at 11 near the Freedom Monument? - Anna"},
]


def call(strategy: str, stream: bool) -> None:
    t0 = time.perf_counter()
    headers = {"Authorization": f"Bearer {KEY}", "X-Privacy-Strategy": strategy, "X-Test-Case": "smoke-01"}
    body = {"model": "gateway", "messages": MESSAGES, "max_tokens": 150, "stream": stream}
    if stream:
        text = ""
        with httpx.stream("POST", URL, json=body, headers=headers, timeout=900) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    delta = json.loads(line[6:])["choices"][0].get("delta", {})
                    text += delta.get("content") or ""
    else:
        r = httpx.post(URL, json=body, headers=headers, timeout=900)
        if r.status_code != 200:
            print(f"--- {strategy}: HTTP {r.status_code} {r.text[:500]}")
            return
        text = r.json()["choices"][0]["message"]["content"]
    print(f"--- {strategy} ({time.perf_counter() - t0:.1f} s) ---\n{text}\n")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for s in args or ["S1", "S2", "S3", "S4", "S5", "S6"]:
        call(s, stream="--stream" in sys.argv)
