"""Check that LM Studio (on this machine or on the PC over the network) is ready for the experiment.

    .venv\\Scripts\\python scripts\\check_lmstudio.py                     uses LMSTUDIO_API_BASE from .env
    .venv\\Scripts\\python scripts\\check_lmstudio.py http://192.168.1.20:1234/v1

Checks: the server answers; the experiment model is loaded under the expected
id; a normal answer with thinking off; speed in tokens/s; the classifier's
JSON-schema call (what S4/S6 use).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
MODEL = yaml.safe_load((ROOT / "config" / "policy.yaml").read_text(encoding="utf-8"))["classifier"]["model"]


def ok(msg: str) -> None:
    print(f"  OK    {msg}")


def fail(msg: str) -> None:
    print(f"  FAIL  {msg}")
    sys.exit(1)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    base = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("LMSTUDIO_API_BASE", "http://localhost:1234/v1")).rstrip("/")
    print(f"LM Studio at {base}, expected model {MODEL}")

    # 1. server and model
    try:
        t0 = time.perf_counter()
        models = [m["id"] for m in httpx.get(f"{base}/models", timeout=10).json().get("data", [])]
        ok(f"server answers ({(time.perf_counter() - t0) * 1000:.0f} ms); models: {models}")
    except Exception as exc:
        fail(f"no connection: {exc!r}\n        On the PC: start the server, turn on 'Serve on Local Network', "
             "allow port 1234 in Windows Firewall (private network), check the IP with ipconfig.")
    if MODEL not in models:
        fail(f"{MODEL} is not available under that id. Load it on the PC (same model as the laptop); "
             "if it shows under another id, tell Claude rather than renaming it in the config.")

    # 2. answer with thinking off + speed
    body = {"model": MODEL, "temperature": 0, "max_tokens": 200, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "Explain in about 100 words what a privacy gateway for an AI assistant does."}]}
    t0 = time.perf_counter()
    r = httpx.post(f"{base}/chat/completions", json=body, timeout=600).json()
    dt = time.perf_counter() - t0
    usage = r.get("usage", {})
    text = r["choices"][0]["message"].get("content") or ""
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    if not text.strip():
        fail(f"empty answer (reasoning tokens {reasoning}): thinking may not be switched off on this LM Studio version")
    ok(f"answer: {len(text.split())} words, {usage.get('completion_tokens')} tokens in {dt:.1f} s "
       f"= {usage.get('completion_tokens', 0) / dt:.1f} tokens/s (reasoning tokens: {reasoning})")

    # 3. classifier call (JSON schema), as S4/S6 do
    sys.path.insert(0, str(ROOT))
    os.environ["LMSTUDIO_API_BASE"] = base
    from privacy_gateway.classifier import LocalClassifier
    from privacy_gateway.policy import load_policy

    res = LocalClassifier(load_policy()).classify(
        [{"role": "user", "content": "Tell Anna I can't come on Friday because of my therapy session."}])
    if not res.ok:
        fail(f"classifier call failed: {res.error}")
    ok(f"classifier: {res.categories}, sensitivity {res.sensitivity}, {res.latency_ms / 1000:.1f} s")
    print("\nReady. Put the hardware of this LM Studio machine in .env as LOCAL_MODEL_HARDWARE "
          "(e.g. 'PC: <CPU>, <GPU> <VRAM>') so every run records it.")


if __name__ == "__main__":
    main()
