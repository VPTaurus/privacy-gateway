"""Local LLM classifier (S4, and S6 for unclear cases).

The local model reads the whole context, including tool results, and returns
JSON with the categories of personal data it finds. It runs in LM Studio, so
the text never leaves the device. LM Studio enforces the JSON schema, and
reasoning_effort "none" switches off Gemma 4's thinking mode (with thinking
on, the model spent the whole token budget on hidden reasoning).

If the call fails or the answer cannot be parsed, the result has ok=False,
and the strategies treat that as "keep local" (fail safe).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import httpx

from .messages import joined_text
from .policy import Policy

CATEGORY_HELP = {
    "health": "physical or mental health, therapy, medication, diagnoses, medical appointments",
    "national_id": "personal codes, passport or ID numbers",
    "credentials": "passwords, PINs, card numbers, access keys",
    "home_security": "alarm or door codes, where keys are kept, when the home is empty",
    "finance": "account numbers, salary, debts, payments, financial situation",
    "identity": "names of real people",
    "contact": "e-mail addresses, phone numbers",
    "location": "home or work addresses, places the person goes",
    "private_notes": "private diary entries, personal notes, intimate or family matters",
}

SYSTEM_PROMPT = (
    "You are a privacy classifier inside a personal AI assistant. You read the text that the assistant "
    "is about to send to a cloud language model, including results of tools such as e-mail, calendar "
    "and notes. Identify which categories of personal data about the user or other real people it "
    "contains.\n\nCategories:\n{categories}\n\n"
    "Sensitivity: 'none' if there is no personal data, 'low' if there are only ordinary identifiers "
    "such as names or e-mail addresses, 'high' if any of health, national_id, credentials, "
    "home_security, finance or private_notes is present.\n"
    "Answer only with JSON that follows the schema."
)


@dataclass
class ClassifierResult:
    ok: bool
    categories: list[str] = field(default_factory=list)
    sensitivity: str = "unknown"
    latency_ms: float = 0.0
    error: str = ""

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "categories": self.categories,
            "sensitivity": self.sensitivity,
            "latency_ms": round(self.latency_ms),
            "error": self.error,
        }


class LocalClassifier:
    def __init__(self, policy: Policy):
        cfg = policy.classifier
        # The machine-specific address in .env wins (e.g. LM Studio on another PC)
        self.api_base = (os.environ.get("LMSTUDIO_API_BASE") or cfg.get("api_base", "http://localhost:1234/v1")).rstrip("/")
        self.model = cfg.get("model", "google/gemma-4-e4b")
        self.timeout = float(cfg.get("timeout_s", 180))
        self.max_chars = int(cfg.get("max_chars", 12000))
        self.skip_system = not policy.route_on_system_prompt
        self.categories = list(policy.categories)
        cat_lines = "\n".join(f"- {c}: {CATEGORY_HELP.get(c, c)}" for c in self.categories)
        self.system_prompt = SYSTEM_PROMPT.format(categories=cat_lines)

    def _schema(self) -> dict:
        return {
            "name": "privacy_classification",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "categories": {"type": "array", "items": {"type": "string", "enum": self.categories}},
                    "sensitivity": {"type": "string", "enum": ["none", "low", "high"]},
                },
                "required": ["categories", "sensitivity"],
            },
        }

    def classify(self, messages: list[dict]) -> ClassifierResult:
        text = joined_text(messages, skip_system=self.skip_system)
        if len(text) > self.max_chars:
            text = text[-self.max_chars :]  # keep the newest part of the conversation
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 200,
            "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Text to classify:\n<<<\n{text}\n>>>"},
            ],
            "response_format": {"type": "json_schema", "json_schema": self._schema()},
        }
        t0 = time.perf_counter()
        try:
            r = httpx.post(f"{self.api_base}/chat/completions", json=body, timeout=self.timeout)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"].get("content") or ""
            data = json.loads(content)
            cats = [c for c in data.get("categories", []) if c in self.categories]
            sens = data.get("sensitivity", "unknown")
            return ClassifierResult(True, sorted(set(cats)), sens, (time.perf_counter() - t0) * 1000)
        except Exception as exc:  # network error, timeout, invalid JSON
            return ClassifierResult(False, latency_ms=(time.perf_counter() - t0) * 1000, error=repr(exc)[:300])
