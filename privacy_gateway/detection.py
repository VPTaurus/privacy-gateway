"""Rule-based detection of personal data with Microsoft Presidio (+ spaCy NER).

Adds custom recognisers to Presidio's defaults:
  - LV_PERSONAL_CODE  Latvian personal code, e.g. 120345-12345;
  - PASSWORD, API_KEY secrets written in the text;
  - *_CONTEXT         keyword patterns that mark a sensitive topic (health,
                      finance, home security). Presidio's NER finds identifiers
                      but not topics, so "my therapy session" would otherwise
                      pass as harmless.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider

from .messages import iter_texts
from .policy import Policy


@dataclass(frozen=True)
class Item:
    """One detected piece of personal data."""

    entity_type: str
    text: str
    score: float
    category: str
    pseudonymize: bool
    message_index: int
    role: str


def _custom_recognizers() -> list[PatternRecognizer]:
    return [
        PatternRecognizer(
            supported_entity="LV_PERSONAL_CODE",
            patterns=[
                Pattern("lv_code_dash", r"\b\d{6}-\d{5}\b", 0.85),
                Pattern("lv_code_nodash", r"\b\d{11}\b", 0.3),  # needs context words to pass
            ],
            context=["personas", "kods", "personal", "code", "identity", "id"],
        ),
        PatternRecognizer(
            supported_entity="PASSWORD",
            patterns=[
                Pattern(
                    "password",
                    r"(?i)\b(?:password|passcode|passphrase|parole|pin(?:\s+code)?)\b\s*(?:is|:|=|-)?\s*[\"']?[^\s\"',;]{3,}",
                    0.8,
                )
            ],
        ),
        PatternRecognizer(
            supported_entity="API_KEY",
            patterns=[
                Pattern(
                    "api_key",
                    r"\b(?:sk-[A-Za-z0-9_\-]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|xox[bap]-[A-Za-z0-9\-]{10,})\b",
                    0.9,
                )
            ],
        ),
        PatternRecognizer(
            supported_entity="HEALTH_CONTEXT",
            patterns=[
                Pattern(
                    "health_terms",
                    r"(?i)\b(?:therap(?:y|ies|ist)|psychiatr\w*|psycholog\w*|counsel+ing|diagnos\w*|medication\w*|"
                    r"prescri\w*|antidepressant\w*|doctor'?s?|GP appointment|clinic\w*|hospital\w*|surgery|"
                    r"depress\w*|anxiety|panic attacks?|blood (?:test|pressure|sugar)|pregnan\w*|HIV|cancer|"
                    r"tumou?r|diabet\w*|insulin|allerg\w*|symptoms?|rehab\w*|chemotherapy|ADHD|"
                    r"dentist|physiotherap\w*|sick leave)\b",
                    0.7,
                )
            ],
        ),
        PatternRecognizer(
            supported_entity="FINANCE_CONTEXT",
            patterns=[
                Pattern(
                    "finance_terms",
                    r"(?i)\b(?:salary|salaries|debts?|loans?|mortgage\w*|overdraft|(?:bank|account) balance|"
                    r"credit score|tax return\w*|payslips?|bankrupt\w*|net worth|pay rise)\b",
                    0.6,
                )
            ],
        ),
        PatternRecognizer(
            supported_entity="HOME_SECURITY_CONTEXT",
            patterns=[
                Pattern(
                    "home_security_terms",
                    r"(?i)\b(?:(?:alarm|door|gate|garage|safe|entry|keypad|lockbox) code|spare key|"
                    r"key (?:is )?(?:under|behind|in) the|alarm system)\b",
                    0.8,
                )
            ],
        ),
    ]


@lru_cache(maxsize=1)
def build_analyzer() -> AnalyzerEngine:
    """Create the Presidio analyzer once (loading spaCy takes several seconds)."""
    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
        }
    )
    analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
    for rec in _custom_recognizers():
        analyzer.registry.add_recognizer(rec)
    return analyzer


def _resolve_overlaps(results: list) -> list:
    """Keep the strongest of overlapping matches (higher score, then longer span)."""
    ordered = sorted(results, key=lambda r: (-r.score, -(r.end - r.start)))
    kept: list = []
    for r in ordered:
        if all(r.end <= k.start or r.start >= k.end for k in kept):
            kept.append(r)
    return sorted(kept, key=lambda r: r.start)


class Detector:
    def __init__(self, policy: Policy, analyzer: AnalyzerEngine | None = None):
        self.policy = policy
        self.analyzer = analyzer or build_analyzer()
        self.entity_types = list(policy.entities)

    def detect_text(self, text: str, message_index: int = 0, role: str = "user") -> list[Item]:
        if not text.strip():
            return []
        results = self.analyzer.analyze(
            text=text,
            language=self.policy.language,
            entities=self.entity_types,
            score_threshold=self.policy.min_score,
        )
        # Identifiers and topic markers overlap legitimately ("Dr. Ozola" is a
        # PERSON and a health hint), so overlaps are resolved within each group.
        ids = [r for r in results if self.policy.entities[r.entity_type].pseudonymize]
        topics = [r for r in results if not self.policy.entities[r.entity_type].pseudonymize]
        items = []
        for r in _resolve_overlaps(ids) + _resolve_overlaps(topics):
            rule = self.policy.entities[r.entity_type]
            items.append(
                Item(
                    entity_type=r.entity_type,
                    text=text[r.start : r.end],
                    score=round(float(r.score), 3),
                    category=rule.category,
                    pseudonymize=rule.pseudonymize,
                    message_index=message_index,
                    role=role,
                )
            )
        return items

    def detect_messages(self, messages: list[dict]) -> list[Item]:
        items: list[Item] = []
        for idx, role, text in iter_texts(messages):
            items.extend(self.detect_text(text, idx, role))
        return items


_FIRST_PERSON = re.compile(r"\b(?:I|I'm|I've|I'll|I'd|me|my|mine|myself)\b")


def speaks_about_user(messages: list[dict]) -> bool:
    """True if a user message uses first-person words (the PRISM first-person flag)."""
    return any(role == "user" and _FIRST_PERSON.search(text) for _, role, text in iter_texts(messages))


def _tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.lower()))


def canonical_values(items: list[Item]) -> dict[str, str]:
    """Map each detected value to the value it stands for.

    A person name whose words are all part of a longer detected name is the
    same person: "Anna" -> "Anna Berzina". Other values map to themselves.
    """
    canon: dict[str, str] = {}
    persons = sorted({it.text.strip() for it in items if it.entity_type == "PERSON"}, key=len, reverse=True)
    for name in persons:
        toks = _tokens(name)
        canon[name] = next((longer for longer in canon.values() if toks and toks <= _tokens(longer)), name)
    for it in items:
        canon.setdefault(it.text.strip(), it.text.strip())
    return canon


def risk_score(items: list[Item], policy: Policy, first_person: bool) -> float:
    """Formula (3.1).

    R = sum of category weights over unique detected items + bonus.
    Identifiers count once per distinct value ("Anna" twice counts once, and
    "Anna" next to "Anna Berzina" is the same person); topic markers count
    once per category (two health words count once).
    The first-person bonus applies only if something was detected.
    """
    canon = canonical_values(items)
    seen: set[tuple[str, str]] = set()
    score = 0.0
    for it in items:
        key = (it.category, canon[it.text.strip()].lower()) if it.pseudonymize else (it.category, "<topic>")
        if key in seen:
            continue
        seen.add(key)
        score += policy.weight(it.category)
    if items and first_person:
        score += policy.first_person_bonus
    return round(score, 3)
