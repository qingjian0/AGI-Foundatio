"""Validate and aggregate the full 200-candidate, five-seed G3 screen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean, pstdev

SEEDS = (17, 29, 43, 71, 101)
TASKS = (
    "delayed_retrieval",
    "compositional_rules",
    "causal_intervention",
    "grid_planning",
    "selective_unknown",
)


def mean_std(values: list[float]) -> dict[str, float]:
    return {"mean": fmean(values), "stddev": pstdev(values)}


def dominates(left: dict[str, float], right: dict[str, float]) -> bool:
    keys = ("macro_ood_em", "worst_task_ood_em")
    maximize = all(left[key] >= right[key] for key in keys)
    minimize = (
        left["ood_latency_ms"] <= right["ood_latency_ms"]
        and left["parameters"] <= right["parameters"]
        and left["peak_memory_mb"] <= right["peak_memory_mb"]
    )
    strict = (
        any(left[key] > right[key] for key in keys)
        or left["ood_latency_ms"] < right["ood_latency_ms"]
        or left["parameters"] < right["parameters"]
        or left["peak_memory_mb"] < right["peak_memory_mb"]
    )
    return maximize and minimize and strict


def load_manifest(path: Path, catalog: str) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    ids = payload["candidate_ids"]
    if len(ids) != 100 or len(set(ids)) != 100:
        raise ValueError(f"{catalog} manifest must contain 100 unique IDs")
    if catalog == "v1" and any(value.startswith("V2-") for value in ids):
        raise ValueError("V1 manifest contains V2 IDs")
    if catalog == "v2" and any(not value.startswith("V2-") for value in ids):
        raise ValueError("V2 manifest contains a non-V2 ID")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--v1-manifest", type=Path, required=True)
    parser.add_argument("--v2-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    expected = {
        **{candidate_id: "v1" for candidate_id in load_manifest(args.v1_manifest, "v1")},
        **{candidate_id: "v2" for candidate_id in load_manifest(args.v2_manifest, "v2")},
    }
    if len(expected) != 200:
        raise ValueError("combined manifests must contain 200 unique candidate IDs")

    reports: dict[str, dict[int, dict]] = {candidate_id: {} for candidate_id in expected}
    for path in sorted(args.input_dir.glob("*.json")):
        if path.name == args.output.name:
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("schema_version") != "g3-five-task-v1":
            continue
        candidate_id = report["candidate_id"]
        seed = int(report["seed"])
        if candidate_id not in expected:
            raise ValueError(f"unexpected candidate report: {candidate_id}")
        if report["catalog"] != expected[candidate_id]:
            raise ValueError(f"catalog mismatch for {candidate_id}")
        if seed not in SEEDS:
            raise ValueError(f"unexpected seed {seed} for {candidate_id}")
        if seed in reports[candidate_id]:
            raise ValueError(f"duplicate report for {candidate_id} seed {seed}")
        if set(report["ood"]["per_task"]) != set(TASKS):
            raise ValueError(f"task coverage mismatch for {candidate_id} seed {seed}")
        reports[candidate_id][seed] = report

    missing = [
        f"{candidate_id}/seed-{seed}"
        for candidate_id, seed_reports in reports.items()
        for seed in SEEDS
        if seed not in seed_reports
    ]
    if missing:
        raise ValueError(f"expected 1000 reports; found {sum(len(x) for x in reports.values())}; missing {missing[:20]}")

    candidates = []
    for candidate_id, seed_reports in reports.items():
        ordered = [seed_reports[seed] for seed in SEEDS]
        parameter_counts = {int(report["parameters"]["total_trainable"]) for report in ordered}
        if len(parameter_counts) != 1:
            raise ValueError(f"parameter count changed across seeds for {candidate_id}")
        task_scores = {
            task: mean_std([float(report["ood"]["per_task"][task]["accuracy"]) for report in ordered])
            for task in TASKS
        }
        macro_scores = [
            fmean(float(report["ood"]["per_task"][task]["accuracy"]) for task in TASKS)
            for report in ordered
        ]
        worst_scores = [
            min(float(report["ood"]["per_task"][task]["accuracy"]) for task in TASKS)
            for report in ordered
        ]
        latency = fmean(float(report["optimization"]["ood_latency_ms_per_example"]) for report in ordered)
        memory = fmean(float(report["optimization"]["peak_process_memory_bytes"]) for report in ordered) / (1024 ** 2)
        parameters = parameter_counts.pop()
        candidates.append({
            "candidate_id": candidate_id,
            "catalog": expected[candidate_id],
            "family": ordered[0]["family"],
            "parameters": parameters,
            "task_ood_exact_match": task_scores,
            "macro_ood_em": mean_std(macro_scores),
            "worst_task_ood_em": mean_std(worst_scores),
            "ood_latency_ms": latency,
            "peak_memory_mb": memory,
            "active_parameters_per_token": fmean(
                float(report["parameters"]["estimated_active_per_token"]) for report in ordered
            ),
            "seed_scores": {
                str(seed): {
                    task: float(seed_reports[seed]["ood"]["per_task"][task]["accuracy"])
                    for task in TASKS
                }
                for seed in SEEDS
            },
        })

    metric_rows = {
        row["candidate_id"]: {
            "macro_ood_em": row["macro_ood_em"]["mean"],
            "worst_task_ood_em": row["worst_task_ood_em"]["mean"],
            "ood_latency_ms": row["ood_latency_ms"],
            "parameters": float(row["parameters"]),
            "peak_memory_mb": row["peak_memory_mb"],
        }
        for row in candidates
    }
    pareto = [
        candidate_id for candidate_id, row in metric_rows.items()
        if not any(
            other_id != candidate_id and dominates(other, row)
            for other_id, other in metric_rows.items()
        )
    ]
    ranked = sorted(
        candidates,
        key=lambda row: (
            -row["macro_ood_em"]["mean"],
            -row["worst_task_ood_em"]["mean"],
            row["macro_ood_em"]["stddev"],
            row["ood_latency_ms"],
            row["parameters"],
        ),
    )
    family_summary = {}
    for family in sorted({row["family"] for row in candidates}):
        members = [row for row in candidates if row["family"] == family]
        family_summary[family] = {
            "count": len(members),
            "mean_macro_ood_em": fmean(row["macro_ood_em"]["mean"] for row in members),
            "best_macro_ood_em": max(row["macro_ood_em"]["mean"] for row in members),
            "mean_worst_task_ood_em": fmean(row["worst_task_ood_em"]["mean"] for row in members),
            "pareto_count": sum(row["candidate_id"] in pareto for row in members),
        }

    summary = {
        "schema_version": "g3-200x5-v1",
        "candidate_count": len(candidates),
        "seed_count": len(SEEDS),
        "report_count": len(candidates) * len(SEEDS),
        "seeds": list(SEEDS),
        "tasks": list(TASKS),
        "pareto_front_candidate_ids": pareto,
        "pareto_front_count": len(pareto),
        "top30_candidate_ids": [row["candidate_id"] for row in ranked[:30]],
        "top10_candidate_ids": [row["candidate_id"] for row in ranked[:10]],
        "family_summary": family_summary,
        "ranked_candidates": ranked,
        "warning": "Synthetic five-task benchmark only; not a general intelligence measurement.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidate_count": len(candidates),
        "seed_count": len(SEEDS),
        "report_count": len(candidates) * len(SEEDS),
        "pareto_front_count": len(pareto),
        "top10": summary["top10_candidate_ids"],
        "output": str(args.output),
    }), flush=True)


if __name__ == "__main__":
    main()
