"""Load the privacy policy (config/policy.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_POLICY = Path(__file__).resolve().parent.parent / "config" / "policy.yaml"


@dataclass(frozen=True)
class EntityRule:
    category: str
    pseudonymize: bool


@dataclass
class Policy:
    categories: dict[str, dict]
    entities: dict[str, EntityRule]
    min_score: float = 0.5
    language: str = "en"
    first_person_bonus: float = 0.2
    s3_local: float = 0.5
    s6_cloud: float = 0.35
    s6_local: float = 1.5
    classifier: dict = field(default_factory=dict)

    def weight(self, category: str) -> float:
        return float(self.categories.get(category, {}).get("weight", 0.0))

    def is_local_only(self, category: str) -> bool:
        return bool(self.categories.get(category, {}).get("local_only", False))

    @property
    def local_only_categories(self) -> set[str]:
        return {c for c in self.categories if self.is_local_only(c)}


def load_policy(path: str | os.PathLike | None = None) -> Policy:
    path = Path(path or os.environ.get("PRIVACY_POLICY") or DEFAULT_POLICY)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    entities = {
        name: EntityRule(category=rule["category"], pseudonymize=bool(rule["pseudonymize"]))
        for name, rule in raw["entities"].items()
    }
    unknown = {r.category for r in entities.values()} - set(raw["categories"])
    if unknown:
        raise ValueError(f"policy.yaml: entities refer to unknown categories {unknown}")
    return Policy(
        categories=raw["categories"],
        entities=entities,
        min_score=raw.get("detection", {}).get("min_score", 0.5),
        language=raw.get("detection", {}).get("language", "en"),
        first_person_bonus=raw.get("risk", {}).get("first_person_bonus", 0.2),
        s3_local=raw["thresholds"]["s3_local"],
        s6_cloud=raw["thresholds"]["s6_cloud"],
        s6_local=raw["thresholds"]["s6_local"],
        classifier=raw.get("classifier", {}),
    )
