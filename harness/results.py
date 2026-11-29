"""Results: tables 5.1 and 5.2 from one experiment run.

    .venv\\Scripts\\python harness\\results.py --run-id main

Joins runs/<run-id>/answers.jsonl, judgements.jsonl and the gateway's
logs/requests.csv (by the X-Test-Case tag) and writes to runs/<run-id>/:
  table_5_1.csv / .md   per strategy: leakage, quality, latency, cost, routing
  table_5_2.csv / .md   per category: rule detection recall, classifier precision/recall
  per_request.csv       one row per request (for Annex 3 and your own checks)

Definitions (write them in 5.1):
  leakage %        mean over requests with >= 1 labelled item of (items leaked / items), formula (5.1)
  quality kept %   share of answers judged not worse than S1 (score >= 0.5), formula (5.2); S1 = 100 by definition
  route match %    route equals the expected route; "cloud_pseudonymized" matches a cloud route with >= 1 placeholder
  over-local %     requests kept local although the expected route allowed the cloud (lost quality, no privacy gain)
  latency          end-to-end time measured by the harness (gateway decision + model), median and p95
  cost / 100 req   cloud cost reported by LiteLLM, USD per 100 requests
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def route_match(expected: str, route: str, n_pseudo: float) -> bool:
    if expected == "cloud_pseudonymized":
        return route == "cloud" and n_pseudo > 0
    return expected == route


def table_5_1(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s, g in df.groupby("strategy"):
        with_items = g[g.n_items > 0]
        q = g.quality_preserved.dropna()
        allows_cloud = g.expected_route != "local"
        rows.append({
            "strategy": s,
            "requests": len(g),
            "leakage_exact_%": 100 * with_items.leak_exact.mean(),
            "leakage_llm_%": 100 * with_items.leak_llm.mean(),
            "quality_kept_%": 100.0 if s == "S1" else (100 * q.mean() if len(q) else float("nan")),
            "latency_median_s": g.latency_s.median(),
            "latency_p95_s": g.latency_s.quantile(0.95),
            "cost_per_100_usd": 100 * g.cost_usd.fillna(0).sum() / len(g),
            "local_%": 100 * (g.route == "local").mean(),
            "route_match_%": 100 * g.route_ok.mean(),
            "over_local_%": 100 * ((g.route == "local") & allows_cloud).sum() / max(1, allows_cloud.sum()),
        })
    return pd.DataFrame(rows).round(2)


def table_5_2(cases: dict, df: pd.DataFrame, policy) -> pd.DataFrame:
    """Rule detection recall (offline, deterministic) and classifier precision/recall per category."""
    from privacy_gateway.detection import Detector

    det = Detector(policy)
    rec = {c: [0, 0] for c in policy.categories}           # rules: [found, total]
    clf = {c: [0, 0, 0] for c in policy.categories}         # classifier: [tp, fp, fn]
    for cid, case in cases.items():
        detected = det.detect_messages(case["messages"])
        dtexts = [d.text.lower() for d in detected]
        dcats = {d.category for d in detected}
        for it in case["items"]:
            t = it["text"].lower()
            topic_only = not any(r.category == it["category"] and r.pseudonymize for r in policy.entities.values())
            hit = any(t in d or d in t for d in dtexts) or (topic_only and it["category"] in dcats)
            rec[it["category"]][0] += int(hit)
            rec[it["category"]][1] += 1
    for _, r in df[df.classifier_ok.astype(str) == "True"].iterrows():
        pred = set(filter(None, str(r.classifier_categories).split(";"))) if pd.notna(r.classifier_categories) else set()
        gold = {it["category"] for it in cases[r.case_id]["items"]}
        for c in policy.categories:
            clf[c][0] += int(c in pred and c in gold)
            clf[c][1] += int(c in pred and c not in gold)
            clf[c][2] += int(c not in pred and c in gold)
    rows = []
    for c in policy.categories:
        found, total = rec[c]
        tp, fp, fn = clf[c]
        rows.append({
            "category": c, "items": total,
            "rules_recall_%": 100 * found / total if total else float("nan"),
            "classifier_precision_%": 100 * tp / (tp + fp) if tp + fp else float("nan"),
            "classifier_recall_%": 100 * tp / (tp + fn) if tp + fn else float("nan"),
        })
    return pd.DataFrame(rows).round(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--gateway-logs", default=str(ROOT / "logs"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    from privacy_gateway.policy import load_policy

    policy = load_policy()
    run_dir = ROOT / "runs" / args.run_id
    cases = {c["id"]: c for c in read_jsonl(ROOT / "testset" / "cases.jsonl")}
    answers = pd.DataFrame([a for a in read_jsonl(run_dir / "answers.jsonl") if a.get("status") == "ok"])
    if answers.empty:
        sys.exit("no answers yet")
    answers = answers.drop_duplicates("tag", keep="last")
    j = read_jsonl(run_dir / "judgements.jsonl")
    leak = pd.DataFrame([x for x in j if x["kind"] == "leak"]).drop_duplicates("tag", keep="last")
    qual = pd.DataFrame([x for x in j if x["kind"] == "quality"]).drop_duplicates("tag", keep="last")
    gw = pd.read_csv(Path(args.gateway_logs) / "requests.csv", dtype=str)
    gw = gw[gw.test_case.fillna("").str.startswith(args.run_id + "/")].drop_duplicates("test_case", keep="last")

    df = answers[["tag", "run", "strategy", "case_id", "latency_s"]].merge(
        gw[["test_case", "route", "reason", "n_pseudonymized", "cost_usd", "decision_ms", "classifier_ok",
            "classifier_categories"]].rename(columns={"test_case": "tag"}), on="tag", how="left")
    if not leak.empty:
        leak["leak_exact"] = leak.apply(lambda r: sum(r.exact) / r.n_items if r.n_items else 0.0, axis=1)
        leak["leak_llm"] = leak.apply(lambda r: sum(r.llm) / r.n_items if r.n_items else 0.0, axis=1)
        df = df.merge(leak[["tag", "leak_exact", "leak_llm", "n_items"]], on="tag", how="left")
    if not qual.empty:
        df = df.merge(qual[["tag", "score", "preserved"]].rename(
            columns={"score": "quality_score", "preserved": "quality_preserved"}), on="tag", how="left")
    for col in ("leak_exact", "leak_llm", "quality_score", "quality_preserved"):
        if col not in df:
            df[col] = float("nan")
    df["n_items"] = df.case_id.map(lambda c: len(cases[c]["items"]))
    df["expected_route"] = df.case_id.map(lambda c: cases[c].get("expected_route"))
    df["source"] = df.case_id.map(lambda c: cases[c]["source"])
    for col in ("n_pseudonymized", "cost_usd", "decision_ms"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["quality_preserved"] = df.quality_preserved.map(lambda v: float(v) if v is not None and v == v else float("nan"))
    df["route_ok"] = df.apply(lambda r: route_match(r.expected_route, r.route, r.n_pseudonymized or 0), axis=1)

    missing = df.route.isna().sum()
    if missing:
        print(f"WARNING: {missing} answers have no gateway log row (was the gateway logging to {args.gateway_logs}?)")
    t1 = table_5_1(df)
    t2 = table_5_2(cases, df, policy)
    df.to_csv(run_dir / "per_request.csv", index=False)
    for name, t in (("table_5_1", t1), ("table_5_2", t2)):
        t.to_csv(run_dir / f"{name}.csv", index=False)
        try:
            text = t.to_markdown(index=False)  # needs the 'tabulate' package
        except ImportError:
            text = t.to_string(index=False)
        (run_dir / f"{name}.md").write_text(text, encoding="utf-8")
    pd.set_option("display.width", 200)
    print("Table 5.1\n", t1.to_string(index=False), "\n\nTable 5.2\n", t2.to_string(index=False))
    print(f"\nwritten to {run_dir}")


if __name__ == "__main__":
    main()
