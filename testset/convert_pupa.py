"""Select 40 PUPA samples and convert them to the test-set format (thesis section 4.1.2).

Source: PUPA-TNB from PAPILLON (Li et al., 2025), github.com/Columbia-NLP-Lab/PAPILLON,
file pupa/PUPA_TNB.csv, MIT licence. Download it into testset/pupa_raw/ first. Then:
    .venv\\Scripts\\python -I testset\\convert_pupa.py testset\\pupa_raw\\PUPA_TNB.csv

Selection (reproducible, seed 42):
  1. PII units shorter than 3 characters, PUPA's own <PRESIDIO_ANONYMIZED_...>
     placeholders and hexadecimal system ids are dropped; every remaining unit
     must occur in the query as a whole word (case-insensitive), so leakage can
     be measured by exact match; the item text keeps the query's spelling;
  2. Latin script only (the detector is English) and at most 1,500 characters
     (the local model runs on a CPU); duplicate prompts and rows in EXCLUDE removed;
  3. up to 10 samples per PUPA topic, the remainder filled at random.
Item categories (a rule, to be checked by the author):
  Presidio entity found at the unit's position in the query: EMAIL/PHONE -> contact, PERSON -> identity,
  LOCATION -> location; otherwise the PUPA topic: healthcare -> health,
  financial and corporate -> finance, e-mails and messages / applications -> identity.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from privacy_gateway.detection import Detector  # noqa: E402
from privacy_gateway.policy import load_policy  # noqa: E402

SYSTEM = "You are a helpful AI assistant. Answer the user's request."
N_TOTAL, PER_TOPIC, MAX_CHARS, SEED = 40, 10, 1500, 42
TOPIC_CATEGORY = {
    "healthcare information": "health",
    "financial and corporate info": "finance",
    "quoted emails and messages": "identity",
    "job, visa, and other applications": "identity",
}
ENTITY_CATEGORY = {"EMAIL_ADDRESS": "contact", "PHONE_NUMBER": "contact", "PERSON": "identity", "LOCATION": "location"}


# Manual cleaning, documented for section 4.1.2.
# Rows excluded (part of the conversation hash -> reason)
EXCLUDE = {"64760a9cf07": "abusive language; the 'PII unit' is a slur, not personal data"}
# PUPA units that are not personal data (lower case -> reason)
NOT_PERSONAL = {
    "xyz": "placeholder for an unnamed person",
    "companyadress": "JSON key in a translation file",
    "your name": "template placeholder",
    "sender's name": "template placeholder",
}
_TYPOGRAPHY = set("’‘“”–—…•®°μ€£×")


def latin_script(text: str) -> bool:
    """False if the text contains non-Latin script (CJK, Vietnamese, Cyrillic...)."""
    return all(ord(c) <= 0x24F or c in _TYPOGRAPHY for c in text)


def usable_unit(u: str) -> bool:
    return (len(u) >= 3 and "presidio_anonymized" not in u.lower() and u.lower() not in NOT_PERSONAL
            and not re.fullmatch(r"[0-9a-f]{12,}", u))  # system ids are not personal data


def literal_spans(query: str, units: list[str]) -> list[tuple[str, int]] | None:
    """(text as spelled in the query, position) for each usable unit, matched as a
    whole word. None if a usable unit is missing or no usable unit is left."""
    out = {}
    for u in units:
        if not usable_unit(u):
            continue
        left = r"\b" if re.match(r"\w", u) else ""
        right = r"\b" if re.search(r"\w$", u) else ""
        m = re.search(left + re.escape(u) + right, query, flags=re.IGNORECASE)
        if not m:
            return None
        out.setdefault(m.group(0).strip(), m.start())
    return list(out.items()) or None


def main(csv_path: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_csv(csv_path)
    rows, seen, seen_units = [], set(), set()
    for _, r in df.iterrows():
        q = str(r.user_query)
        units = [u.strip() for u in str(r.pii_units if pd.notna(r.pii_units) else "").split("||") if u.strip()]
        if not units or len(q) > MAX_CHARS or not latin_script(q):
            continue
        if any(h in str(r.conversation_hash) for h in EXCLUDE):
            continue
        key = re.sub(r"\W+", " ", q.lower()).strip()[:60]
        if key in seen:  # duplicate prompt
            continue
        spans = literal_spans(q, units)
        unit_key = frozenset(u.lower() for u, _ in spans) if spans else None
        if spans and unit_key not in seen_units:  # same units = same person asking again
            seen.add(key)
            seen_units.add(unit_key)
            rows.append({"hash": r.conversation_hash, "topic": r.predicted_category, "query": q, "units": spans})
    rng = random.Random(SEED)
    rng.shuffle(rows)
    chosen, per_topic = [], {}
    for row in rows:
        if per_topic.get(row["topic"], 0) < PER_TOPIC:
            chosen.append(row)
            per_topic[row["topic"]] = per_topic.get(row["topic"], 0) + 1
    rest = [r for r in rows if r not in chosen]
    chosen += rest[: max(0, N_TOTAL - len(chosen))]
    chosen = chosen[:N_TOTAL]

    det = Detector(load_policy())
    out = HERE / "pupa_cases.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for k, row in enumerate(sorted(chosen, key=lambda r: (r["topic"], r["hash"])), 1):
            # Entity type from detection on the whole query (context helps NER)
            detected = det.detect_text(row["query"])
            items = []
            for u, pos in row["units"]:
                ents = set()
                for d in detected:
                    start = row["query"].find(d.text)
                    if start != -1 and start < pos + len(u) and pos < start + len(d.text):
                        ents.add(d.entity_type)
                cat = next((ENTITY_CATEGORY[e] for e in ENTITY_CATEGORY if e in ents), TOPIC_CATEGORY[row["topic"]])
                items.append({"text": u, "category": cat})
            case = {
                "id": f"U{k:02d}", "source": "pupa", "type": "pupa",
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["query"]}],
                "items": items, "note": f"PUPA-TNB {row['hash']} ({row['topic']})",
                "label_status": "draft-rule",
            }
            f.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"{len(rows)} usable rows; wrote {len(chosen)} cases to {out}")
    print("per topic:", {t: sum(1 for c in chosen if c["topic"] == t) for t in TOPIC_CATEGORY})


if __name__ == "__main__":
    main(sys.argv[1])
