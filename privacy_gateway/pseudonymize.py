"""Pseudonymisation with reversible placeholders (S5, and S6 when cloud is allowed).

"Anna Berzina" -> "<PERSON_1>" in everything sent to the cloud; the mapping
stays in the gateway's memory for the duration of one request and is used to
put the real values back into the cloud model's answer.

Every known value is replaced everywhere in the request, not only where the
detector found it. If Presidio spots "Anna" in the user message but misses it
in an e-mail body, the name is still hidden there.
"""

from __future__ import annotations

import re
from collections import defaultdict

from .detection import Item, canonical_values
from .messages import map_texts

# Short labels used inside placeholders
LABELS = {
    "PERSON": "PERSON",
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "LOCATION": "LOCATION",
    "IP_ADDRESS": "IP",
    "IBAN_CODE": "IBAN",
    "CREDIT_CARD": "CARD",
    "LV_PERSONAL_CODE": "PERSONAL_CODE",
    "US_SSN": "SSN",
    "US_PASSPORT": "PASSPORT",
    "PASSWORD": "SECRET",
    "API_KEY": "SECRET",
}

# Placeholders as the model may write them back: <PERSON_1>, PERSON_1, <PERSON 1>
_PLACEHOLDER_OUT = re.compile(r"<?\b([A-Z]+(?:_[A-Z]+)*)[_ ](\d+)\b>?")


class Pseudonymizer:
    def __init__(self) -> None:
        self.forward: dict[str, str] = {}  # original text -> placeholder
        self.reverse: dict[str, str] = {}  # placeholder -> original text
        self._counters: dict[str, int] = defaultdict(int)

    def add(self, original: str, entity_type: str) -> str:
        original = original.strip()
        if original in self.forward:
            return self.forward[original]
        label = LABELS.get(entity_type, entity_type)
        self._counters[label] += 1
        placeholder = f"<{label}_{self._counters[label]}>"
        self.forward[original] = placeholder
        self.reverse[placeholder] = original
        return placeholder

    def add_items(self, items: list[Item]) -> None:
        """Register detected values. Name parts share the full name's placeholder:
        "Anna Berzina" -> <PERSON_1> and "Anna" -> <PERSON_1>, so the cloud model
        sees one person, not two. The answer is restored with the full name."""
        canon = canonical_values(items)
        ordered = sorted((it for it in items if it.pseudonymize and len(it.text.strip()) >= 2),
                         key=lambda it: len(it.text), reverse=True)
        for it in ordered:
            original = it.text.strip()
            full = canon.get(original, original)
            if full != original and full in self.forward:
                self.forward[original] = self.forward[full]  # alias, reverse keeps the full name
            else:
                self.add(original, it.entity_type)

    def _pattern(self) -> re.Pattern | None:
        if not self.forward:
            return None
        # Longest first, so "Anna Berzina" wins over "Anna"
        alternatives = sorted(self.forward, key=len, reverse=True)
        return re.compile(r"(?<!\w)(" + "|".join(re.escape(a) for a in alternatives) + r")(?!\w)")

    def apply_text(self, text: str) -> str:
        pattern = self._pattern()
        if pattern is None:
            return text
        return pattern.sub(lambda m: self.forward[m.group(1)], text)

    def apply_messages(self, messages: list[dict]) -> list[dict]:
        pattern = self._pattern()
        if pattern is None:
            return messages
        return map_texts(messages, lambda t: pattern.sub(lambda m: self.forward[m.group(1)], t))

    def restore_text(self, text: str) -> str:
        if not self.reverse or not text:
            return text

        def repl(m: re.Match) -> str:
            key = f"<{m.group(1)}_{m.group(2)}>"
            return self.reverse.get(key, m.group(0))

        return _PLACEHOLDER_OUT.sub(repl, text)

    @property
    def size(self) -> int:
        return len(self.forward)


class StreamRestorer:
    """Restores placeholders in a streamed answer.

    A placeholder can be split across chunks ("<PERS" + "ON_1>"), so text that
    could still be the start of a placeholder is held back until it is complete.
    """

    _MAX_HOLD = 40

    def __init__(self, pseudonymizer: Pseudonymizer):
        self.p = pseudonymizer
        self.buffer = ""

    def feed(self, chunk: str) -> str:
        self.buffer += chunk
        cut = self.buffer.rfind("<")
        if cut != -1 and ">" not in self.buffer[cut:] and len(self.buffer) - cut < self._MAX_HOLD:
            ready, self.buffer = self.buffer[:cut], self.buffer[cut:]
        else:
            ready, self.buffer = self.buffer, ""
        return self.p.restore_text(ready)

    def flush(self) -> str:
        ready, self.buffer = self.buffer, ""
        return self.p.restore_text(ready)
