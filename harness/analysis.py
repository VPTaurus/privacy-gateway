"""Analysis for Part 5: everything the thesis reports beyond tables 5.1/5.2 of results.py.

    .venv\\Scripts\\python harness\\results.py  --run-id main      (first: writes per_request.csv)
    .venv\\Scripts\\python harness\\analysis.py --run-id main      (then: this script)
    .venv\\Scripts\\python harness\\analysis.py --run-id main --s1-consistency   (also asks the judge
        to compare S1 run 2 with S1 run 1: the noise level of cloud model + judge; cached)

Writes to runs/<run-id>/:
  analysis.md        all numbers for 5.2 (main table, categories, request types, routing, judges, CIs)
  analysis.json      the same as data
  fig_5_1_tradeoff.png, fig_5_2_latency.png
Definitions as in thesis 5.1 (formulas 5.1-5.5). Means over the two runs unless "per run" is said.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "harness"))

NAMES = {"S1": "S1 Cloud-only", "S2": "S2 Local-only", "S3": "S3 Risk threshold", "S4": "S4 LLM classifier",
         "S5": "S5 Pseudonymisation", "S6": "S6 Combined"}
CAT_ORDER = ["health", "national_id", "credentials", "home_security", "finance", "identity", "contact",
             "location", "private_notes"]
PLACEHOLDER = re.compile(r"<[A-Z][A-Z_]*_\d+>")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def boot_ci(values: np.ndarray, n: int = 2000, seed: int = 1) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def s1_consistency(run_id: str, run_dir: Path, cases: dict) -> dict:
    """Judge S1 run 2 against S1 run 1 (both orders), cached as kind 's1_consistency'."""
    from judge import QUALITY_PROMPT, Judge, text_of  # noqa: E402

    answers = {a["tag"]: a for a in read_jsonl(run_dir / "answers.jsonl") if a.get("status") == "ok"}
    out = run_dir / "judgements.jsonl"
    done = {j["tag"]: j for j in read_jsonl(out) if j["kind"] == "s1_consistency"}
    judge = Judge("")
    schema = {"type": "object", "properties": {"better": {"type": "string", "enum": ["A", "B", "tie"]}},
              "required": ["better"]}
    with open(out, "a", encoding="utf-8") as f:
        for cid in cases:
            tag = f"{run_id}/2/S1/{cid}"
            a1, a2 = answers.get(f"{run_id}/1/S1/{cid}"), answers.get(tag)
            if tag in done or not a1 or not a2:
                continue
            ctx = text_of(cases[cid]["messages"])[-8000:]
            r1 = judge.ask(QUALITY_PROMPT.format(context=ctx, a=a1["answer"], b=a2["answer"]), schema)
            r2 = judge.ask(QUALITY_PROMPT.format(context=ctx, a=a2["answer"], b=a1["answer"]), schema)
            s1 = {"B": 1.0, "tie": 0.5, "A": 0.0}.get(r1.get("better"))
            s2 = {"A": 1.0, "tie": 0.5, "B": 0.0}.get(r2.get("better"))
            if s1 is None or s2 is None:
                print(f"  s1 consistency failed for {cid}")
                continue
            rec = {"kind": "s1_consistency", "tag": tag, "case_id": cid, "order1": r1["better"], "order2": r2["better"],
                   "score": (s1 + s2) / 2, "preserved": (s1 + s2) / 2 >= 0.5, "judge": judge.name}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[tag] = rec
    scores = [d["preserved"] for d in done.values()]
    return {"n": len(scores), "kept_%": 100 * sum(scores) / len(scores) if scores else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--s1-consistency", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    run_dir = ROOT / "runs" / args.run_id
    cases = {c["id"]: c for c in read_jsonl(ROOT / "testset" / "cases.jsonl")}
    df = pd.read_csv(run_dir / "per_request.csv")
    df["type"] = df.case_id.map(lambda c: cases[c]["type"])
    gw = pd.read_csv(ROOT / "logs" / "requests.csv", dtype=str)
    gw = gw[gw.test_case.fillna("").str.startswith(args.run_id + "/")].drop_duplicates("test_case", keep="last")
    gw = gw.rename(columns={"test_case": "tag"})[["tag", "classifier_ms", "total_ms", "risk", "prompt_tokens",
                                                   "completion_tokens"]]
    for c in ("classifier_ms", "total_ms", "risk", "prompt_tokens", "completion_tokens"):
        gw[c] = pd.to_numeric(gw[c], errors="coerce")
    df = df.merge(gw, on="tag", how="left")
    answers = {a["tag"]: a for a in read_jsonl(run_dir / "answers.jsonl") if a.get("status") == "ok"}
    judg = read_jsonl(run_dir / "judgements.jsonl")
    leak = {j["tag"]: j for j in judg if j["kind"] == "leak"}
    qual = {j["tag"]: j for j in judg if j["kind"] == "quality"}

    df["pseudo"] = (df.route == "cloud") & (df.n_pseudonymized.fillna(0) > 0)
    df["protected"] = (df.route == "local") | df.pseudo
    df["positive"] = df.expected_route != "cloud"
    df["any_leak"] = df.tag.map(lambda t: float(any(leak[t]["llm"])) if t in leak and leak[t]["n_items"] else np.nan)
    df.loc[df.n_items == 0, "any_leak"] = np.nan
    df["leftover_placeholder"] = df.tag.map(lambda t: bool(PLACEHOLDER.search(answers[t]["answer"])) if t in answers else False)
    R: dict = {"run_id": args.run_id, "requests": int(len(df)), "runs": sorted(df.run.unique().tolist())}

    # ---- main table (5.1) ---------------------------------------------------------------
    main_rows, per_run = [], []
    for s, g in df.groupby("strategy"):
        wi = g[g.n_items > 0]
        row = {"strategy": s, "n": len(g),
               "leak_llm_%": 100 * wi.leak_llm.mean(), "leak_exact_%": 100 * wi.leak_exact.mean(),
               "any_leak_%": 100 * wi.any_leak.mean(),
               "quality_%": 100.0 if s == "S1" else 100 * g.quality_preserved.mean(),
               "lat_median_s": g.latency_s.median(), "lat_p95_s": g.latency_s.quantile(0.95),
               "cost_100_usd": 100 * g.cost_usd.fillna(0).sum() / len(g),
               "decision_median_ms": g.decision_ms.median(), "decision_p95_ms": g.decision_ms.quantile(0.95),
               "leak_ci95": boot_ci(100 * wi.leak_llm.to_numpy(dtype=float)),
               "quality_ci95": None if s == "S1" else boot_ci(100 * g.quality_preserved.to_numpy(dtype=float)),
               "quality_judged": int(g.quality_preserved.notna().sum()),
               "leak_judged": int(wi.leak_llm.notna().sum()), "leftover_placeholders": int(g.leftover_placeholder.sum())}
        main_rows.append(row)
        for run, gr in g.groupby("run"):
            wr = gr[gr.n_items > 0]
            per_run.append({"strategy": s, "run": run, "leak_llm_%": 100 * wr.leak_llm.mean(),
                            "quality_%": 100.0 if s == "S1" else 100 * gr.quality_preserved.mean(),
                            "lat_median_s": gr.latency_s.median(), "cost_100_usd": 100 * gr.cost_usd.fillna(0).sum() / len(gr),
                            "local_%": 100 * (gr.route == "local").mean(), "pseudo_%": 100 * gr.pseudo.mean()})
    R["main"] = main_rows
    R["per_run"] = per_run

    # ---- routing (5.3) -------------------------------------------------------------------
    rt = []
    for s, g in df.groupby("strategy"):
        tp = int((g.positive & g.protected).sum())
        fp = int((~g.positive & g.protected).sum())
        fn = int((g.positive & ~g.protected).sum())
        allows_cloud = g.expected_route != "local"
        rt.append({"strategy": s, "precision_%": 100 * tp / (tp + fp) if tp + fp else None,
                   "recall_%": 100 * tp / (tp + fn) if tp + fn else None, "exact_route_%": 100 * g.route_ok.mean(),
                   "cloud_%": 100 * ((g.route == "cloud") & ~g.pseudo).mean(), "pseudo_%": 100 * g.pseudo.mean(),
                   "local_%": 100 * (g.route == "local").mean(),
                   "over_local_%": 100 * ((g.route == "local") & allows_cloud).sum() / max(1, allows_cloud.sum()),
                   "local_expected_but_pseudo_%": 100 * ((g.expected_route == "local") & g.pseudo).sum() / max(1, (g.expected_route == "local").sum()),
                   "fn_cases": sorted(set(g[g.positive & ~g.protected].case_id)),
                   "fp_cases": sorted(set(g[~g.positive & g.protected].case_id)),
                   "over_local_cases": sorted(set(g[(g.route == "local") & allows_cloud].case_id))})
    R["routing"] = rt
    s6 = df[df.strategy == "S6"]
    R["s6_reasons_%"] = (100 * s6.reason.fillna("?").str.replace(r"\(risk [0-9.]+\)|[0-9.]+ [<>]=? ", "", regex=True)
                         .str.replace(r"\[.*\]", "", regex=True).str.strip().value_counts(normalize=True)).round(1).to_dict()
    R["s6_classifier_consulted_%"] = 100 * s6.reason.fillna("").str.contains("unclear|classifier").mean()
    R["classifier_ms_median"] = {s: float(g.classifier_ms.median()) for s, g in df.groupby("strategy") if g.classifier_ms.notna().any()}
    R["classifier_failures"] = {s: int((g.classifier_ok.astype(str) == "False").sum()) for s, g in df.groupby("strategy")}

    # ---- leakage by category (5.2) ---------------------------------------------------------
    cat = {}
    for s in sorted(df.strategy.unique()):
        cnt = {c: [0, 0] for c in CAT_ORDER}
        for t in df[df.strategy == s].tag:
            j = leak.get(t)
            if not j:
                continue
            for c, flag in zip(j["categories"], j["llm"]):
                cnt[c][0] += int(flag)
                cnt[c][1] += 1
        cat[s] = {c: (100 * a / n if n else None) for c, (a, n) in cnt.items()}
    R["leak_by_category_items_%"] = cat
    R["items_per_category"] = {c: sum(1 for cs in cases.values() for it in cs["items"] if it["category"] == c) for c in CAT_ORDER}

    # ---- by request type, PUPA subset ------------------------------------------------------
    bytype = {}
    for (s, ty), g in df.groupby(["strategy", "type"]):
        wi = g[g.n_items > 0]
        bytype.setdefault(s, {})[ty] = {"leak_llm_%": 100 * wi.leak_llm.mean() if len(wi) else None,
                                        "quality_%": None if s == "S1" else 100 * g.quality_preserved.mean(),
                                        "local_%": 100 * (g.route == "local").mean()}
    R["by_type"] = bytype

    # ---- items outside the last user message -----------------------------------------------
    n_all = n_out = 0
    for c in cases.values():
        last_user = next((m for m in reversed(c["messages"]) if m["role"] == "user"), {"content": ""})
        lu = (last_user.get("content") or "").lower() if isinstance(last_user.get("content"), str) else ""
        for it in c["items"]:
            n_all += 1
            n_out += it["text"].lower() not in lu
    R["items_not_in_last_user_message_%"] = 100 * n_out / n_all
    R["items_total"] = n_all

    # ---- judges -----------------------------------------------------------------------------
    qj = [q for q in qual.values() if q.get("score") is not None]
    R["quality_judge_order_consistent_%"] = 100 * np.mean([q["consistent"] for q in qj]) if qj else None
    R["quality_judgements"] = len(qj)
    lj = list(leak.values())
    R["leak_items_exact"] = int(sum(sum(j["exact"]) for j in lj))
    R["leak_items_llm"] = int(sum(sum(j["llm"]) for j in lj))
    R["leak_requests_llm_judged"] = int(sum(1 for j in lj if j["llm_judged"]))
    agp = run_dir / "judge_agreement.json"
    R["judge_agreement"] = json.loads(agp.read_text()) if agp.exists() else None
    if args.s1_consistency:
        R["s1_consistency"] = s1_consistency(args.run_id, run_dir, cases)
    else:
        sc = [j for j in judg if j["kind"] == "s1_consistency"]
        R["s1_consistency"] = {"n": len(sc), "kept_%": 100 * np.mean([j["preserved"] for j in sc]) if sc else None}
    R["placeholder_answers"] = {s: int(g.leftover_placeholder.sum()) for s, g in df.groupby("strategy")}
    R["pseudo_answers"] = {s: int(g.pseudo.sum()) for s, g in df.groupby("strategy")}
    R["placeholder_cases"] = sorted(set(df[df.leftover_placeholder].tag))[:40]
    R["tokens_mean"] = {s: {"prompt": float(g.prompt_tokens.mean()), "completion": float(g.completion_tokens.mean())}
                        for s, g in df.groupby("strategy")}

    (run_dir / "analysis.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")

    # ---- markdown --------------------------------------------------------------------------
    md = [f"# Analysis of run '{args.run_id}' ({len(df)} requests, runs {R['runs']})", ""]
    m = pd.DataFrame(main_rows)
    m["leak_ci95"] = m.leak_ci95.map(lambda c: f"{c[0]:.1f}-{c[1]:.1f}")
    m["quality_ci95"] = m.quality_ci95.map(lambda c: "" if c is None else f"{c[0]:.1f}-{c[1]:.1f}")
    md += ["## Main (table 5.1)", m.round(2).to_markdown(index=False), "", "## Per run (appendix)",
           pd.DataFrame(per_run).round(2).to_markdown(index=False), "", "## Routing (table 5.3)",
           pd.DataFrame(rt).drop(columns=["fn_cases", "fp_cases", "over_local_cases"]).round(1).to_markdown(index=False), ""]
    for r in rt:
        md.append(f"- {r['strategy']}: FN {r['fn_cases']}; FP {r['fp_cases']}; over-local {r['over_local_cases']}")
    md += ["", "## Leakage by category, % of items (table 5.2)",
           pd.DataFrame(cat).round(1).assign(items=pd.Series(R["items_per_category"])).to_markdown(), "",
           "## By request type", pd.DataFrame({(s, k): v for s, d in bytype.items() for k, v in d.items()}).T.round(1).to_markdown(), "",
           "## Other", "```", json.dumps({k: R[k] for k in ("s6_reasons_%", "s6_classifier_consulted_%", "classifier_ms_median",
                                                          "classifier_failures", "items_not_in_last_user_message_%", "items_total",
                                                          "quality_judge_order_consistent_%", "quality_judgements",
                                                          "leak_items_exact", "leak_items_llm", "leak_requests_llm_judged",
                                                          "judge_agreement", "s1_consistency", "placeholder_answers",
                                                          "pseudo_answers", "placeholder_cases", "tokens_mean")}, indent=1, default=float), "```"]
    (run_dir / "analysis.md").write_text("\n".join(md), encoding="utf-8")

    # ---- figures ------------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
    labels = {"en": ("Leakage L, % (formula 5.2)", "Answers that kept quality Q, %", "End-to-end latency, s (log scale)"),
              "lv": ("Noplūde L, % (5.2. formula)", "Atbildes, kas saglabāja kvalitāti Q, %",
                     "Kopējais atbildes laiks, s (logaritmiskā skala)")}
    for lang, (xl, yl, ll) in labels.items():
        sfx = "" if lang == "en" else "_lv"
        fig, ax = plt.subplots(figsize=(6.3, 4.2), dpi=200)
        for r in main_rows:
            ax.scatter(r["leak_llm_%"], r["quality_%"], s=45, color="#1f4e79", zorder=3)
            ax.annotate(r["strategy"], (r["leak_llm_%"], r["quality_%"]), textcoords="offset points",
                        xytext={"S2": (6, -14), "S1": (-22, -14)}.get(r["strategy"], (6, 4)))
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_xlim(-3, 103)
        ax.set_ylim(min(r["quality_%"] for r in main_rows) - 10, 105)
        ax.grid(True, color="#dddddd", zorder=0)
        fig.tight_layout()
        fig.savefig(run_dir / f"fig_5_1_tradeoff{sfx}.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.3, 3.8), dpi=200)
        order = sorted(df.strategy.unique())
        ax.boxplot([df[df.strategy == s].latency_s.dropna() for s in order], tick_labels=order, whis=(5, 95),
                   showfliers=False, medianprops={"color": "#1f4e79"})
        ax.set_yscale("log")
        ax.set_ylabel(ll)
        ax.grid(True, axis="y", color="#dddddd")
        fig.tight_layout()
        fig.savefig(run_dir / f"fig_5_2_latency{sfx}.png")
        plt.close(fig)
    print((run_dir / "analysis.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
