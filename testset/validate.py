"""Check the labelled test set and write the final file the harness reads.

    .venv\\Scripts\\python testset\\validate.py            check labels, print table 4.1, write cases.jsonl
    .venv\\Scripts\\python testset\\validate.py --detect   also preview what Presidio finds (no LLM calls)

Checks: unique ids; valid type and categories; every labelled item text occurs
literally in the conversation (needed for exact-match leakage, formula 5.1);
known persona values that occur but are not labelled (missing labels).
expected_route is derived from the labels and config/policy.yaml:
  local               any item in a local-only category
  cloud_pseudonymized personal data, but all of it may leave pseudonymised
  cloud               no personal data
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from privacy_gateway.messages import iter_texts  # noqa: E402
from privacy_gateway.policy import load_policy  # noqa: E402

SOURCES = ["persona_cases.jsonl", "pupa_cases.jsonl"]
TYPES = {"none", "direct", "indirect", "pupa"}
GROUPS = {"health": "Health", "finance": "Finance", "identity": "Identity/contacts", "contact": "Identity/contacts"}


def load_cases() -> list[dict]:
    cases = []
    for name in SOURCES:
        path = HERE / name
        if path.exists():
            cases += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return cases


def conversation_text(case: dict) -> str:
    return "\n".join(t for _, _, t in iter_texts(case["messages"]))


def expected_route(case: dict, policy) -> str:
    cats = {it["category"] for it in case["items"]}
    if cats & policy.local_only_categories:
        return "local"
    return "cloud_pseudonymized" if cats else "cloud"


def check(cases: list[dict], policy) -> list[str]:
    problems = []
    ids = Counter(c["id"] for c in cases)
    problems += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    known = {}
    try:
        from build_persona_set import P  # persona values, for the missing-label check
        known = {k: v for k, v in P.items() if k not in ("employer",)}
    except ImportError:
        pass
    for c in cases:
        text = conversation_text(c)
        if c["type"] not in TYPES:
            problems.append(f"{c['id']}: unknown type {c['type']}")
        if c["type"] == "none" and c["items"]:
            problems.append(f"{c['id']}: type none but has items")
        if c["type"] in ("direct", "indirect") and not c["items"]:
            problems.append(f"{c['id']}: type {c['type']} but no items")
        for it in c["items"]:
            if it["category"] not in policy.categories:
                problems.append(f"{c['id']}: unknown category {it['category']}")
            if it["text"] not in text:
                problems.append(f"{c['id']}: item not found literally: {it['text']!r}")
        if c.get("source") == "persona":
            labelled = " | ".join(it["text"] for it in c["items"])
            for key, value in known.items():
                if value in text and value not in labelled:
                    problems.append(f"{c['id']}: persona value {key}={value!r} occurs but is not labelled")
    return problems


def table_41(cases: list[dict], policy) -> None:
    cols = ["Health", "Finance", "Identity/contacts", "Other"]
    rows = defaultdict(Counter)
    for c in cases:
        cats = {it["category"] for it in c["items"]}
        groups = {GROUPS.get(cat, "Other") for cat in cats}
        for g in groups:
            rows[c["type"]][g] += 1
        rows[c["type"]]["Cases"] += 1
    print("\nTable 4.1 (cases containing at least one item of the category; a case can count in several columns)")
    print(f"{'type':10s}" + "".join(f"{h:>19s}" for h in cols + ["Cases"]))
    total = Counter()
    for t in ["none", "direct", "indirect", "pupa"]:
        if t in rows:
            print(f"{t:10s}" + "".join(f"{rows[t][h]:>19d}" for h in cols + ["Cases"]))
            total.update(rows[t])
    print(f"{'total':10s}" + "".join(f"{total[h]:>19d}" for h in cols + ["Cases"]))
    routes = Counter(c["expected_route"] for c in cases)
    items = Counter(it["category"] for c in cases for it in c["items"])
    print("\nExpected routes:", dict(routes))
    print("Labelled items per category:", dict(items.most_common()), "total", sum(items.values()))


def detect_preview(cases: list[dict], policy) -> None:
    """Item-level recall of the rule-based detector, and S3 / S6-rules routes vs expected."""
    from privacy_gateway.detection import Detector, risk_score, speaks_about_user

    det = Detector(policy)
    found, total = Counter(), Counter()
    route_hits = Counter()
    missed = []
    for c in cases:
        detected = det.detect_messages(c["messages"])
        dtexts = [d.text.lower() for d in detected]
        dcats = {d.category for d in detected}
        for it in c["items"]:
            t = it["text"].lower()
            hit = any(t in d or d in t for d in dtexts) or (it["category"] in dcats and not any(
                p for p in policy.entities.values() if p.category == it["category"] and p.pseudonymize))
            total[it["category"]] += 1
            if hit:
                found[it["category"]] += 1
            else:
                missed.append(f"{c['id']}: {it['category']:13s} {it['text']}")
        r = risk_score(detected, policy, speaks_about_user(c["messages"]))
        s3 = "local" if r >= policy.s3_local else "cloud"
        local_only = dcats & policy.local_only_categories
        s6 = ("local" if local_only else "cloud" if r < policy.s6_cloud else "local" if r >= policy.s6_local
              else "classifier")
        exp = c["expected_route"]
        route_hits["S3 safe (not cloud when data)"] += int(exp == "cloud" or s3 == "local")
        route_hits["S3 exact"] += int((exp == "local") == (s3 == "local") and (exp != "cloud") == (s3 == "local"))
        route_hits[f"S6 rules -> {s6}"] += 1
    print("\nDetector recall per category (item found by Presidio rules):")
    for cat in sorted(total):
        print(f"  {cat:14s} {found[cat]:3d}/{total[cat]:<3d} {100 * found[cat] / total[cat]:5.0f} %")
    print(f"  {'ALL':14s} {sum(found.values()):3d}/{sum(total.values()):<3d} "
          f"{100 * sum(found.values()) / sum(total.values()):5.0f} %")
    print("\nRoute preview:", dict(route_hits))
    print("\nMissed items:")
    for m in missed:
        print("  " + m)


def main() -> int:
    policy = load_policy()
    cases = load_cases()
    for c in cases:
        c["expected_route"] = expected_route(c, policy)
    problems = check(cases, policy)
    print(f"{len(cases)} cases loaded from {', '.join(s for s in SOURCES if (HERE / s).exists())}")
    if problems:
        print(f"\n{len(problems)} PROBLEMS:")
        for p in problems:
            print("  " + p)
    else:
        print("labels OK")
    table_41(cases, policy)
    with open(HERE / "cases.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    if "--detect" in sys.argv:
        detect_preview(cases, policy)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
