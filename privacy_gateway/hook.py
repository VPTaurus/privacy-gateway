"""LiteLLM proxy hook: the privacy checkpoint.

Clients ask for model "gateway". Before LiteLLM calls a back-end, this hook
  1. picks the strategy (header X-Privacy-Strategy, or metadata.privacy_strategy,
     or the GATEWAY_DEFAULT_STRATEGY environment variable, default S6);
  2. runs it on the messages (Presidio, classifier, pseudonymiser);
  3. points the request at model "local" or "cloud" and replaces the messages;
  4. logs the decision and the exact payload.
After the answer arrives it puts the real values back in place of placeholders
(also for streamed answers) and writes the CSV row.

Requests for any other model name (e.g. "local", "cloud", or the judges) pass
through untouched.

The pseudonym mapping is kept in this process's memory only and dropped when
the request ends; it is never logged or sent anywhere.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from typing import Any

import litellm
from litellm.integrations.custom_logger import CustomLogger

from . import request_log
from .pseudonymize import Pseudonymizer, StreamRestorer
from .strategies import CLOUD, Gateway

GATEWAY_MODEL = "gateway"
ROUTE_MODELS = {CLOUD: os.environ.get("GATEWAY_CLOUD_MODEL", "cloud"), "local": "local"}


def _header(data: dict, name: str) -> str | None:
    headers = (data.get("proxy_server_request") or {}).get("headers") or {}
    for k, v in headers.items():
        if k.lower() == name:
            return v
    return None


class PrivacyGatewayHook(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.gateway = Gateway()
        self.default_strategy = os.environ.get("GATEWAY_DEFAULT_STRATEGY", "S6").upper()
        self._state: dict[str, dict[str, Any]] = {}  # request id -> decision state (in memory only)

    # ---- before the call -----------------------------------------------------

    async def async_pre_call_hook(self, user_api_key_dict, cache, data: dict, call_type):
        if data.get("model") != GATEWAY_MODEL or "messages" not in data:
            return data
        t0 = time.perf_counter()
        meta = data.setdefault("metadata", {}) or {}
        strategy = (
            _header(data, "x-privacy-strategy") or meta.get("privacy_strategy") or self.default_strategy
        ).upper()
        test_case = _header(data, "x-test-case") or meta.get("test_case") or ""

        # Presidio and the classifier are blocking calls: run them off the event loop
        decision = await asyncio.to_thread(self.gateway.decide, data["messages"], strategy)
        model = ROUTE_MODELS[decision.route]
        request_id = uuid.uuid4().hex[:12]

        data["model"] = model
        data["messages"] = decision.messages
        meta["privacy_request_id"] = request_id
        data["metadata"] = meta

        self._state[request_id] = {
            "t0": t0,
            "decision": decision,
            "test_case": test_case,
            "model": model,
        }
        request_log.write_payload(
            {
                "request_id": request_id,
                "test_case": test_case,
                "strategy": decision.strategy,
                "route": decision.route,
                "model": model,
                "messages": decision.messages,
            }
        )
        return data

    # ---- after the call ------------------------------------------------------

    def _pop(self, data: dict) -> dict | None:
        rid = ((data or {}).get("metadata") or {}).get("privacy_request_id")
        return self._state.pop(rid, None) if rid else None

    def _peek_pseudonymizer(self, data: dict) -> Pseudonymizer | None:
        rid = ((data or {}).get("metadata") or {}).get("privacy_request_id")
        st = self._state.get(rid) if rid else None
        return st["decision"].pseudonymizer if st else None

    @staticmethod
    def _restore_message(message: Any, p: Pseudonymizer) -> None:
        if getattr(message, "content", None):
            message.content = p.restore_text(message.content)
        for call in getattr(message, "tool_calls", None) or []:
            fn = getattr(call, "function", None)
            if fn is not None and getattr(fn, "arguments", None):
                fn.arguments = p.restore_text(fn.arguments)

    def _log(self, st: dict, rid: str, status: str, usage: Any = None, cost: float = 0.0, error: str = ""):
        s = st["decision"].summary()
        clf = s["classifier"] or {}
        request_log.write_row(
            {
                "request_id": rid,
                "test_case": st["test_case"],
                "strategy": s["strategy"],
                "route": s["route"],
                "model": st["model"],
                "reason": s["reason"],
                "risk": s["risk"],
                "entity_types": json.dumps(s["entity_types"]),
                "categories": ";".join(s["categories"]),
                "classifier_ok": clf.get("ok", ""),
                "classifier_categories": ";".join(clf.get("categories", [])) if clf else "",
                "classifier_ms": clf.get("latency_ms", ""),
                "n_pseudonymized": s["n_pseudonymized"],
                "decision_ms": s["decision_ms"],
                "total_ms": round((time.perf_counter() - st["t0"]) * 1000),
                "prompt_tokens": getattr(usage, "prompt_tokens", "") if usage else "",
                "completion_tokens": getattr(usage, "completion_tokens", "") if usage else "",
                "cost_usd": round(cost, 6),
                "status": status,
                "error": error[:300],
            }
        )

    async def async_post_call_success_hook(self, data: dict, user_api_key_dict, response):
        rid = ((data or {}).get("metadata") or {}).get("privacy_request_id")
        st = self._pop(data)
        if st is None:
            return response
        p = st["decision"].pseudonymizer
        if p is not None and p.size:
            for choice in getattr(response, "choices", []) or []:
                self._restore_message(getattr(choice, "message", None), p)
        cost = 0.0
        if st["decision"].route == CLOUD:
            try:
                cost = float(litellm.completion_cost(completion_response=response) or 0.0)
            except Exception:
                cost = 0.0
        self._log(st, rid, "ok", getattr(response, "usage", None), cost)
        return response

    async def async_post_call_failure_hook(self, request_data: dict, original_exception, user_api_key_dict,
                                           traceback_str=None):
        rid = ((request_data or {}).get("metadata") or {}).get("privacy_request_id")
        st = self._pop(request_data)
        if st is not None:
            self._log(st, rid, "error", error=repr(original_exception))
        return None

    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data: dict):
        p = self._peek_pseudonymizer(request_data)
        if p is None or not p.size:
            async for chunk in response:
                yield chunk
            rid = ((request_data or {}).get("metadata") or {}).get("privacy_request_id")
            st = self._pop(request_data)
            if st is not None:
                self._log(st, rid, "ok (stream)")
            return

        restorers: dict[Any, StreamRestorer] = {}
        pending = None
        async for chunk in response:
            for choice in getattr(chunk, "choices", []) or []:
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue
                if getattr(delta, "content", None):
                    r = restorers.setdefault(("content", choice.index), StreamRestorer(p))
                    delta.content = r.feed(delta.content)
                for call in getattr(delta, "tool_calls", None) or []:
                    fn = getattr(call, "function", None)
                    if fn is not None and getattr(fn, "arguments", None):
                        r = restorers.setdefault(("tool", choice.index, call.index), StreamRestorer(p))
                        fn.arguments = r.feed(fn.arguments)
            if pending is not None:
                yield pending
            pending = chunk
        if pending is not None:
            # Release text still held back, appended to the last chunk
            for key, r in restorers.items():
                rest = r.flush()
                if rest and key[0] == "content":
                    for choice in pending.choices or []:
                        if choice.index == key[1] and choice.delta is not None:
                            choice.delta.content = (choice.delta.content or "") + rest
            yield pending
        rid = ((request_data or {}).get("metadata") or {}).get("privacy_request_id")
        st = self._pop(request_data)
        if st is not None:
            self._log(st, rid, "ok (stream)")


proxy_handler_instance = PrivacyGatewayHook()
