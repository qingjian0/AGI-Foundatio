"""Validate and Pareto-filter the 100-candidate G1 screen reports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _metrics(report: dict[str, Any]) -> dict[str, float]:
    return {
        "ood_exact_match": float(report["ood"]["exact_match"]),
        "ood_teacher_forced_byte_accuracy": float(report["ood"]["teacher_forced"]["byte_accuracy"]),
        "active_parameters_per_token": float(report["parameters"]["estimated_active_per_token"]),
        "total_trainable_parameters": float(report["parameters"]["total_trainable"]),
        "input_tokens_per_second": float(report["optimization"]["input_tokens_per_second"]),
        "ood_latency_ms_per_example": float(report["optimization"]["ood_latency_ms_per_example"]),
        "peak_process_memory_bytes": float(report["optimization"]["peak_process_memory_bytes"]),
    }


def _dominates(left: dict[str, float], right: dict[str, float]) -> bool:
    maximize = ("ood_exact_match", "ood_teacher_forced_byte_accuracy", "input_tokens_per_second")
    minimize = (
        "active_parameters_per_token",
        "total_trainable_parameters",
        "ood_latency_ms_per_example",
        "peak_process_memory_bytes",
    )
    no_worse = all(left[key] >= right[key] for key in maximize) and all(
        left[key] <= right[key] for key in minimize
    )
    strictly_better = any(left[key] > right[key] for key in maximize) or any(
        left[key] < right[key] for key in minimize
    )
    return no_worse and strictly_better


def aggregate_reports(reports: list[dict[str, Any]], expected_count: int = 100) -> dict[str, Any]:
    if len(reports) != expected_count:
        raise ValueError(f"expected {expected_count} candidate reports, found {len(reports)}")
    ids = [str(report["candidate_id"]) for report in reports]
    if len(set(ids)) != len(ids):
        raise ValueError("candidate reports contain duplicate IDs")
    protocols = [report["protocol"] for report in reports]
    invariant_keys = ("seed", "steps", "batch_size", "learning_rate", "dataset_sha256", "train_examples", "ood_examples")
    for key in invariant_keys:
        values = {protocol.get(key) for protocol in protocols}
        if len(values) != 1:
            raise ValueError(f"G1 protocol mismatch for {key}: {sorted(map(str, values))}")
    rows = [
        {
            "candidate_id": str(report["candidate_id"]),
            "family": str(report["family"]),
            "factors": report["factors"],
            "metrics": _metrics(report),
        }
        for report in reports
    ]
    metric_rows = {row["candidate_id"]: row["metrics"] for row in rows}
    front = sorted(
        candidate_id
        for candidate_id, metrics in metric_rows.items()
        if not any(
            other_id != candidate_id and _dominates(other_metrics, metrics)
            for other_id, other_metrics in metric_rows.items()
        )
    )
    leaders = sorted(
        rows,
        key=lambda row: (
            -row["metrics"]["ood_exact_match"],
            -row["metrics"]["ood_teacher_forced_byte_accuracy"],
            -row["metrics"]["input_tokens_per_second"],
            row["metrics"]["total_trainable_parameters"],
        ),
    )
    return {
        "schema_version": "g1-screen-aggregate-v1",
        "candidate_count": len(rows),
        "protocol": protocols[0],
        "pareto_front_candidate_ids": front,
        "leaders_by_ood_then_accuracy_then_throughput": [
            {"candidate_id": row["candidate_id"], "family": row["family"], "metrics": row["metrics"]}
            for row in leaders[:20]
        ],
        "candidates": leaders,
        "selection_policy": "Pareto dominance across OOD exact match, OOD byte accuracy, active/total parameters, throughput, latency, and peak process memory; no composite weighted score.",
        "warning": "Single-seed low-budget synthetic screen; Pareto survivors require multi-seed G2/G3 confirmation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=100)
    args = parser.parse_args()
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.input_dir.glob("*.json"))
        if path.resolve() != args.output.resolve()
    ]
    summary = aggregate_reports(reports, args.expected_count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidate_count": summary["candidate_count"],
        "pareto_front_count": len(summary["pareto_front_candidate_ids"]),
        "output": str(args.output),
    }), flush=True)


if __name__ == "__main__":
    main()
