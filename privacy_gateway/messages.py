"""Read and rewrite the text inside OpenAI-format chat messages.

Text can sit in three places, and the gateway must cover all of them,
because personal data often arrives in tool results, not in the user's words:
  - message["content"] as a string (system, user, assistant, tool messages);
  - message["content"] as a list of parts with {"type": "text", "text": ...};
  - assistant message["tool_calls"][i]["function"]["arguments"] (a JSON string).
"""

from __future__ import annotations

import copy
from typing import Callable, Iterator


def iter_texts(messages: list[dict]) -> Iterator[tuple[int, str, str]]:
    """Yield (message index, role, text) for every text field."""
    for i, msg in enumerate(messages):
        role = msg.get("role", "")
        content = msg.get("content")
        if isinstance(content, str):
            yield i, role, content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    yield i, role, part["text"]
        for call in msg.get("tool_calls") or []:
            args = (call.get("function") or {}).get("arguments")
            if isinstance(args, str):
                yield i, role, args


def map_texts(messages: list[dict], fn: Callable[[str], str]) -> list[dict]:
    """Return a deep copy of the messages with fn applied to every text field."""
    out = copy.deepcopy(messages)
    for msg in out:
        content = msg.get("content")
        if isinstance(content, str):
            msg["content"] = fn(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    part["text"] = fn(part["text"])
        for call in msg.get("tool_calls") or []:
            func = call.get("function") or {}
            if isinstance(func.get("arguments"), str):
                func["arguments"] = fn(func["arguments"])
    return out


def joined_text(messages: list[dict], skip_system: bool = False) -> str:
    """All text as one string, each part prefixed with its role (for the classifier)."""
    lines = []
    for _, role, text in iter_texts(messages):
        if skip_system and role == "system":
            continue
        lines.append(f"[{role}] {text}")
    return "\n".join(lines)
