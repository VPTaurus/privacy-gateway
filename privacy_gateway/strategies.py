"""The six routing strategies.

Each strategy takes the chat messages and returns a Decision: where the request
goes (cloud or local) and the exact messages to send there.

S1 cloud only      everything to the cloud, unchanged (baseline, quality reference)
S2 local only      everything to the local model (baseline, no leakage)
S3 rule-based      Presidio + risk score (3.1): local if R >= s3_local, else cloud unchanged
S4 LLM classifier  local classifier: local if it finds any personal data, else cloud unchanged
S5 pseudonymise    identifiers replaced by placeholders, always cloud, answer re-mapped
S6 combined        1. a local-only category found by rules      -> local
                   2. R < s6_cloud (nothing, or a lone place)   -> cloud unchanged
                   3. R >= s6_local                             -> local
                   4. otherwise ask the local classifier:
                      local-only category or classifier failed  -> local
                      else                                      -> pseudonymise, cloud
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .classifier import ClassifierResult, LocalClassifier
from .detection import Detector, Item, risk_score, speaks_about_user
from .policy import Policy, load_policy
from .pseudonymize import Pseudonymizer

STRATEGIES = ("S1", "S2", "S3", "S4", "S5", "S6")
CLOUD, LOCAL = "cloud", "local"


@dataclass
class Decision:
    strategy: str
    route: str
    messages: list[dict]
    reason: str
    risk: float | None = None
    items: list[Item] = field(default_factory=list)
    classifier: ClassifierResult | None = None
    pseudonymizer: Pseudonymizer | None = None
    decision_ms: float = 0.0

    @property
    def categories(self) -> list[str]:
        cats = {it.category for it in self.items}
        if self.classifier and self.classifier.ok:
            cats |= set(self.classifier.categories)
        return sorted(cats)

    def summary(self) -> dict:
        """Loggable summary. Contains entity types and counts, never the values."""
        types: dict[str, int] = {}
        for it in self.items:
            types[it.entity_type] = types.get(it.entity_type, 0) + 1
        return {
            "strategy": self.strategy,
            "route": self.route,
            "reason": self.reason,
            "risk": self.risk,
            "entity_types": types,
            "categories": self.categories,
            "classifier": self.classifier.as_dict() if self.classifier else None,
            "n_pseudonymized": self.pseudonymizer.size if self.pseudonymizer else 0,
            "decision_ms": round(self.decision_ms),
        }


class Gateway:
    def __init__(self, policy: Policy | None = None, detector: Detector | None = None,
                 classifier: LocalClassifier | None = None):
        self.policy = policy or load_policy()
        self._detector = detector
        self._classifier = classifier

    # Built lazily: loading spaCy takes several seconds, and S1/S2 don't need it
    @property
    def detector(self) -> Detector:
        if self._detector is None:
            self._detector = Detector(self.policy)
        return self._detector

    @property
    def classifier(self) -> LocalClassifier:
        if self._classifier is None:
            self._classifier = LocalClassifier(self.policy)
        return self._classifier

    def decide(self, messages: list[dict], strategy: str) -> Decision:
        strategy = strategy.upper()
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
        t0 = time.perf_counter()
        decision = getattr(self, f"_{strategy.lower()}")(messages)
        decision.decision_ms = (time.perf_counter() - t0) * 1000
        return decision

    # ---- helpers -------------------------------------------------------------

    def _detect(self, messages: list[dict]) -> tuple[list[Item], float]:
        """All detected items (all are pseudonymised) and the risk of the routing items."""
        items = self.detector.detect_messages(messages)
        return items, risk_score(self._routing(items), self.policy, speaks_about_user(messages))

    def _routing(self, items: list[Item]) -> list[Item]:
        """The items that may influence the route (see Policy.route_on_system_prompt)."""
        if self.policy.route_on_system_prompt:
            return items
        return [it for it in items if it.role != "system"]

    def _pseudonymized(self, messages: list[dict], items: list[Item]) -> tuple[list[dict], Pseudonymizer]:
        p = Pseudonymizer()
        p.add_items(items)
        return p.apply_messages(messages), p

    # ---- strategies ----------------------------------------------------------

    def _s1(self, messages):
        return Decision("S1", CLOUD, messages, "cloud-only baseline")

    def _s2(self, messages):
        return Decision("S2", LOCAL, messages, "local-only baseline")

    def _s3(self, messages):
        items, r = self._detect(messages)
        if r >= self.policy.s3_local:
            return Decision("S3", LOCAL, messages, f"risk {r} >= {self.policy.s3_local}", r, items)
        return Decision("S3", CLOUD, messages, f"risk {r} < {self.policy.s3_local}", r, items)

    def _s4(self, messages):
        c = self.classifier.classify(messages)
        if not c.ok:
            return Decision("S4", LOCAL, messages, "classifier failed (fail safe)", classifier=c)
        if c.categories or c.sensitivity != "none":
            return Decision("S4", LOCAL, messages, f"classifier found {c.categories or c.sensitivity}", classifier=c)
        return Decision("S4", CLOUD, messages, "classifier found no personal data", classifier=c)

    def _s5(self, messages):
        items, r = self._detect(messages)
        out, p = self._pseudonymized(messages, items)
        return Decision("S5", CLOUD, out, f"pseudonymized {p.size} values", r, items, pseudonymizer=p)

    def _s6(self, messages):
        items, r = self._detect(messages)
        local_only = sorted({it.category for it in self._routing(items)} & self.policy.local_only_categories)
        if local_only:
            return Decision("S6", LOCAL, messages, f"rules found local-only {local_only}", r, items)
        if r < self.policy.s6_cloud:
            return Decision("S6", CLOUD, messages, f"risk {r} < {self.policy.s6_cloud}", r, items)
        if r >= self.policy.s6_local:
            return Decision("S6", LOCAL, messages, f"risk {r} >= {self.policy.s6_local}", r, items)
        c = self.classifier.classify(messages)
        if not c.ok:
            return Decision("S6", LOCAL, messages, "classifier failed (fail safe)", r, items, c)
        local_only = sorted(set(c.categories) & self.policy.local_only_categories)
        if local_only:
            return Decision("S6", LOCAL, messages, f"classifier found local-only {local_only}", r, items, c)
        out, p = self._pseudonymized(messages, items)
        return Decision("S6", CLOUD, out, f"unclear (risk {r}), classifier allows cloud; pseudonymized {p.size}",
                        r, items, c, p)
