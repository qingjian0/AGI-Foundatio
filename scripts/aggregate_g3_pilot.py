"""Aggregate the focused G3 benchmark v0.2 retrieval pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean, pstdev

EXPECTED = {"HIE-005": "v1", "V2-021": "v2", "V2-025": "v2", "EPI-005": "v1", "V2-024": "v2"}
SEEDS = (17, 29, 43, 71, 101)
TASKS = ("delayed_retrieval", "compositional_rules", "causal_intervention", "grid_planning", "selective_unknown")

def stats(values: list[float]) -> dict[str, float]:
    return {"mean": fmean(values), "stddev": pstdev(values)}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports: dict[str, dict[int, dict]] = {candidate: {} for candidate in EXPECTED}
    for path in sorted(args.input_dir.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("protocol", {}).get("benchmark") != "cognitive-benchmark-v0.2":
            raise ValueError(f"wrong benchmark version in {path.name}")
        candidate, seed = report["candidate_id"], int(report["seed"])
        if candidate not in EXPECTED or report["catalog"] != EXPECTED[candidate]:
            raise ValueError(f"unexpected candidate/catalog in {path.name}")
        if seed not in SEEDS or seed in reports[candidate]:
            raise ValueError(f"unexpected or duplicate seed in {path.name}")
        if set(report["ood"]["per_task"]) != set(TASKS):
            raise ValueError(f"task coverage mismatch in {path.name}")
        if report["protocol"]["max_prompt_bytes"] > report["protocol"]["context_length"]:
            raise ValueError(f"prompt exceeds context in {path.name}")
        reports[candidate][seed] = report
    missing = [f"{c}/seed-{s}" for c, by_seed in reports.items() for s in SEEDS if s not in by_seed]
    if missing:
        raise ValueError(f"missing {len(missing)} reports: {missing}")
    ranked = []
    for candidate, by_seed in reports.items():
        ordered = [by_seed[seed] for seed in SEEDS]
        task_stats = {task: stats([float(r["ood"]["per_task"][task]["accuracy"]) for r in ordered]) for task in TASKS}
        macro = [fmean(float(r["ood"]["per_task"][task]["accuracy"]) for task in TASKS) for r in ordered]
        train_retrieval = [float(r["train"]["per_task"]["delayed_retrieval"]["accuracy"]) for r in ordered]
        ood_retrieval = [float(r["ood"]["per_task"]["delayed_retrieval"]["accuracy"]) for r in ordered]
        ranked.append({
            "candidate_id": candidate, "catalog": EXPECTED[candidate], "family": ordered[0]["family"],
            "parameters": ordered[0]["parameters"]["total_trainable"],
            "context_length": ordered[0]["protocol"]["context_length"],
            "max_prompt_bytes": ordered[0]["protocol"]["max_prompt_bytes"],
            "macro_ood_em": stats(macro),
            "train_delayed_retrieval_em": stats(train_retrieval),
            "ood_delayed_retrieval_em": stats(ood_retrieval),
            "task_ood_em": task_stats,
            "ood_latency_ms": fmean(float(r["optimization"]["ood_latency_ms_per_example"]) for r in ordered),
        })
    ranked.sort(key=lambda row: (-row["macro_ood_em"]["mean"], -row["ood_delayed_retrieval_em"]["mean"], row["macro_ood_em"]["stddev"], row["ood_latency_ms"]))
    summary = {"schema_version": "g3-retrieval-pilot-v0.2", "candidate_count": len(ranked),
               "seed_count": len(SEEDS), "report_count": sum(len(x) for x in reports.values()),
               "seeds": list(SEEDS), "tasks": list(TASKS), "ranked_candidates": ranked,
               "warning": "Focused synthetic pilot only; not a general intelligence measurement."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"candidate_count": len(ranked), "report_count": summary["report_count"],
                      "top": ranked[0]["candidate_id"], "top_macro_ood_em": ranked[0]["macro_ood_em"]["mean"],
                      "top_delayed_retrieval_ood_em": ranked[0]["ood_delayed_retrieval_em"]["mean"],
                      "output": str(args.output)}), flush=True)

if __name__ == "__main__":
    main()
