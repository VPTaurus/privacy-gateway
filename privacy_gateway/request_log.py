"""Per-request logs used by the experiment (table 4.3).

logs/requests.csv   one row per request: route, timings, tokens, cost. No personal data.
logs/payloads.jsonl the exact messages sent to the chosen back-end. Leakage
                    (formula 5.1) is measured on the cloud payloads.
                    CONTAINS PERSONAL DATA: git-ignored, keep it local.
"""

from __future__ import annotations

import csv
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

LOG_DIR = Path(os.environ.get("GATEWAY_LOG_DIR") or Path(__file__).resolve().parent.parent / "logs")

CSV_FIELDS = [
    "timestamp", "request_id", "test_case", "strategy", "route", "model", "reason", "risk",
    "entity_types", "categories", "classifier_ok", "classifier_categories", "classifier_ms",
    "n_pseudonymized", "decision_ms", "total_ms", "prompt_tokens", "completion_tokens",
    "cost_usd", "status", "error",
]

_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_payload(record: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"timestamp": _now(), **record}, ensure_ascii=False)
    with _lock, open(LOG_DIR / "payloads.jsonl", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_row(row: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / "requests.csv"
    row = {"timestamp": _now(), **row}
    with _lock:
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
