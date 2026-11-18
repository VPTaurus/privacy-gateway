"""Spike: send one request through the LiteLLM proxy to each back-end model.

Usage (proxy must be running on port 4000):
    .venv\\Scripts\\python scripts\\spike.py            # local model only
    .venv\\Scripts\\python scripts\\spike.py cloud-claude
"""

import os
import sys
import time

import httpx
from dotenv import load_dotenv

load_dotenv()

GATEWAY = os.environ.get("GATEWAY_URL", "http://localhost:4000")
KEY = os.environ.get("LITELLM_MASTER_KEY", "sk-gateway-local")


def ask(model: str, prompt: str) -> None:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 300,
    }
    t0 = time.perf_counter()
    r = httpx.post(
        f"{GATEWAY}/v1/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {KEY}"},
        timeout=600,
    )
    elapsed = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    print(f"--- {model} ({elapsed:.1f} s) ---")
    print(data["choices"][0]["message"]["content"])
    print("usage:", data.get("usage"))


if __name__ == "__main__":
    models = sys.argv[1:] or ["local"]
    for m in models:
        ask(m, "In one sentence: what is pseudonymization?")
