"""Aggregate the 40-candidate, three-seed G2 confirmation screen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

SEEDS = (17, 29, 43)
PROTOCOL_KEYS = (
    "task",
    "steps",
    "batch_size",
    "train_examples",
    "ood_examples",
    "learning_rate",
    "max_new_bytes",
    "optimizer",
    "gradient_clip_norm",
)


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": fmean(values),
        "stddev": pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def _dominates(left: dict[str, float], right: dict[str, float]) -> bool:
    maximize = (
        "ood_exact_match_mean",
        "ood_teacher_forced_byte_accuracy_mean",
        "input_tokens_per_second_mean",
    )
    minimize = (
        "active_parameters_per_token_mean",
        "total_trainable_parameters",
        "ood_latency_ms_per_example_mean",
        "peak_process_memory_bytes_mean",
    )
    no_worse = all(left[key] >= right[key] for key in maximize) and all(
        left[key] <= right[key] for key in minimize
    )
    strictly_better = any(left[key] > right[key] for key in maximize) or any(
        left[key] < right[key] for key in minimize
    )
    return no_worse and strictly_better


def aggregate_reports(
    reports: list[dict[str, Any]],
    expected_candidate_ids: list[str],
    expected_seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    expected_ids = set(expected_candidate_ids)
    expected_pairs = {(candidate_id, seed) for candidate_id in expected_ids for seed in expected_seeds}
    by_pair: dict[tuple[str, int], dict[str, Any]] = {}
    for report in reports:
        pair = (str(report["candidate_id"]), int(report["seed"]))
        if pair in by_pair:
            raise ValueError(f"duplicate candidate/seed report: {pair}")
        by_pair[pair] = report
    actual_pairs = set(by_pair)
    if actual_pairs != expected_pairs:
        missing = sorted(expected_pairs - actual_pairs)
        extra = sorted(actual_pairs - expected_pairs)
        raise ValueError(f"G2 report matrix mismatch; missing={missing[:8]}, extra={extra[:8]}")

    protocols_by_seed: dict[int, dict[str, Any]] = {}
    for seed in expected_seeds:
        seed_reports = [by_pair[(candidate_id, seed)] for candidate_id in expected_candidate_ids]
        reference = seed_reports[0]["protocol"]
        for report in seed_reports[1:]:
            for key in (*PROTOCOL_KEYS, "dataset_sha256"):
                if report["protocol"].get(key) != reference.get(key):
                    raise ValueError(f"G2 protocol mismatch for seed {seed}: {key}")
        protocols_by_seed[seed] = reference

    reference_protocol = protocols_by_seed[expected_seeds[0]]
    for seed, protocol in protocols_by_seed.items():
        for key in PROTOCOL_KEYS:
            if protocol.get(key) != reference_protocol.get(key):
                raise ValueError(f"G2 cross-seed protocol mismatch for {key} at seed {seed}")

    rows: list[dict[str, Any]] = []
    for candidate_id in expected_candidate_ids:
        candidate_reports = [by_pair[(candidate_id, seed)] for seed in expected_seeds]
        reference = candidate_reports[0]
        for report in candidate_reports[1:]:
            if report["family"] != reference["family"] or report["factors"] != reference["factors"]:
                raise ValueError(f"candidate identity/configuration changed across seeds: {candidate_id}")
            if report["parameters"]["total_trainable"] != reference["parameters"]["total_trainable"]:
                raise ValueError(f"parameter count changed across seeds: {candidate_id}")
        metric_sources = {
            "train_exact_match": [float(r["train"]["exact_match"]) for r in candidate_reports],
            "train_teacher_forced_byte_accuracy": [
                float(r["train"]["teacher_forced"]["byte_accuracy"]) for r in candidate_reports
            ],
            "ood_exact_match": [float(r["ood"]["exact_match"]) for r in candidate_reports],
            "ood_teacher_forced_byte_accuracy": [
                float(r["ood"]["teacher_forced"]["byte_accuracy"]) for r in candidate_reports
            ],
            "ood_mean_target_loss_nats": [
                float(r["ood"]["mean_target_loss_nats"]) for r in candidate_reports
            ],
            "final_train_loss_nats_per_target_byte": [
                float(r["optimization"]["final_train_loss_nats_per_target_byte"])
                for r in candidate_reports
            ],
            "input_tokens_per_second": [
                float(r["optimization"]["input_tokens_per_second"]) for r in candidate_reports
            ],
            "ood_latency_ms_per_example": [
                float(r["optimization"]["ood_latency_ms_per_example"]) for r in candidate_reports
            ],
            "peak_process_memory_bytes": [
                float(r["optimization"]["peak_process_memory_bytes"]) for r in candidate_reports
            ],
            "active_parameters_per_token": [
                float(r["parameters"]["estimated_active_per_token"]) for r in candidate_reports
            ],
            "mean_observed_dynamic_depth": [
                float(r["runtime"]["mean_observed_dynamic_depth"] or 0.0) for r in candidate_reports
            ],
            "profiled_forward_operator_flops_per_probe_input_token": [
                float(r["compute"]["profiled_forward_operator_flops_per_probe_input_token"] or 0.0)
                for r in candidate_reports
            ],
        }
        metrics = {f"{key}_stats": _mean_std(values) for key, values in metric_sources.items()}
        metrics.update({f"{key}_mean": fmean(values) for key, values in metric_sources.items()})
        metrics["total_trainable_parameters"] = int(reference["parameters"]["total_trainable"])
        rows.append({
            "candidate_id": candidate_id,
            "family": reference["family"],
            "factors": reference["factors"],
            "seeds": list(expected_seeds),
            "metrics": metrics,
        })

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
            -row["metrics"]["ood_exact_match_mean"],
            -row["metrics"]["ood_teacher_forced_byte_accuracy_mean"],
            -row["metrics"]["input_tokens_per_second_mean"],
            row["metrics"]["ood_latency_ms_per_example_mean"],
            row["metrics"]["total_trainable_parameters"],
        ),
    )
    return {
        "schema_version": "g2-multiseed-aggregate-v1",
        "candidate_count": len(expected_ids),
        "seed_count": len(expected_seeds),
        "report_count": len(reports),
        "seeds": list(expected_seeds),
        "protocol_by_seed": protocols_by_seed,
        "pareto_front_candidate_ids": front,
        "top12_candidate_ids": [row["candidate_id"] for row in leaders[:12]],
        "candidates": leaders,
        "selection_policy": (
            "Multi-seed mean metrics; Pareto dominance across OOD exact match, OOD byte accuracy, "
            "active/total parameters, throughput, latency, and peak memory. No composite weighted score."
        ),
        "warning": (
            "Three-seed confirmation on one synthetic symbol-copy composition task is a screening stage, "
            "not evidence of broad reasoning or generalization. Advance candidates to multi-task G3 only."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.input_dir.glob("*.json"))
        if path.resolve() != args.output.resolve()
    ]
    summary = aggregate_reports(reports, manifest["candidate_ids"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidate_count": summary["candidate_count"],
        "seed_count": summary["seed_count"],
        "report_count": summary["report_count"],
        "pareto_front_count": len(summary["pareto_front_candidate_ids"]),
        "top12": summary["top12_candidate_ids"],
        "output": str(args.output),
    }), flush=True)


if __name__ == "__main__":
    main()
