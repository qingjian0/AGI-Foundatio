"""Run parameter-matched associative retrieval v4 experiments."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from train_task_model import evaluate, example_loss_components

from agi_ai.associative_retrieval_stats import cluster_bootstrap_mean_ci
from agi_ai.associative_retrieval_v4 import build_associative_retrieval_splits_v4
from agi_ai.foundation import PARAMETER_BUDGET, FoundationModel
from agi_ai.foundation_memory import MEMORY_PARAMETER_BUDGET, FoundationMemoryModel
from agi_ai.symbolic_oracle import solve_example

VARIANTS = {
    "recurrent-a": ("a", 0, "learned"),
    "memory-b-cap64": ("b", 64, "learned"),
    "memory-b-cap256": ("b", 256, "learned"),
    "memory-b-no-read": ("b", 256, "disabled"),
    "memory-b-shuffled": ("b", 256, "shuffled_values"),
}


def build_model(name: str) -> nn.Module:
    kind, capacity, mode = VARIANTS[name]
    return FoundationModel() if kind == "a" else FoundationMemoryModel(
        memory_capacity=capacity, memory_read_mode=mode
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--permutations", nargs="+", type=int, default=[101, 202])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--stop-loss-weight", type=float, default=0.1)
    parser.add_argument("--train-count", type=int, default=8)
    parser.add_argument("--ood-maps-per-length", type=int, default=64)
    parser.add_argument("--ood-queries-per-map", type=int, default=1)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/associative-retrieval-v4"))
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.train_count, args.ood_maps_per_length,
           args.ood_queries_per_map) < 1:
        raise SystemExit("steps, batch size, train count, map count, and queries per map must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict] = []
    for variant in args.variants:
        for permutation in args.permutations:
            train, evaluations = build_associative_retrieval_splits_v4(
                permutation, args.train_count, args.ood_maps_per_length,
                args.ood_queries_per_map,
            )
            examples = train + [item for group in evaluations.values() for item in group]
            if any(solve_example(item) != item.target for item in examples):
                raise RuntimeError("symbolic oracle validation failed")
            if any(len(item.target.encode("utf-8")) != 1 for item in examples):
                raise RuntimeError("targets must be one UTF-8 byte")
            for seed in args.seeds:
                random.seed(seed + permutation)
                torch.manual_seed(seed)
                model = build_model(variant)
                params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                expected = PARAMETER_BUDGET if variant == "recurrent-a" else MEMORY_PARAMETER_BUDGET
                if params != expected or params != 129_600:
                    raise RuntimeError(f"parameter mismatch: {variant}={params}")
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
                started = time.perf_counter()
                first_loss = final_loss = None
                first_target_loss = final_target_loss = None
                first_stop_loss = final_stop_loss = None
                model.train()
                for _ in range(args.steps):
                    batch = random.choices(train, k=args.batch_size)
                    components = [
                        example_loss_components(model, item, torch.device("cpu"))
                        for item in batch
                    ]
                    target_loss = torch.stack([item[0] for item in components]).mean()
                    stop_loss = torch.stack([item[1] for item in components]).mean()
                    loss = target_loss + args.stop_loss_weight * stop_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    value = float(loss.detach())
                    first_loss = value if first_loss is None else first_loss
                    final_loss = value
                    first_target_loss = (
                        float(target_loss.detach()) if first_target_loss is None else first_target_loss
                    )
                    final_target_loss = float(target_loss.detach())
                    first_stop_loss = (
                        float(stop_loss.detach()) if first_stop_loss is None else first_stop_loss
                    )
                    final_stop_loss = float(stop_loss.detach())
                train_metrics = evaluate(model, train, torch.device("cpu"), max_new_bytes=2)
                map_results: dict[str, dict] = {}
                ood_summary: dict[str, dict] = {}
                for length, group in evaluations.items():
                    grouped: dict[str, list] = {}
                    for item in group:
                        grouped.setdefault(item.metadata["map_id"], []).append(item)

                    # Evaluate each OOD query once, then derive all summaries from
                    # cached query results. The previous path repeated inference for
                    # map, whole-group, and position-bucket aggregates.
                    per_query: list[dict] = []
                    for item in group:
                        metrics = evaluate(model, [item], torch.device("cpu"), max_new_bytes=2)
                        per_query.append({
                            "map_id": item.metadata["map_id"],
                            "map_sha256": item.metadata["map_sha256"],
                            "query_position_bucket": item.metadata["query_position_bucket"],
                            "exact_match": metrics["exact_match"],
                            "correct": metrics["correct"],
                            "total": metrics["total"],
                            "byte_correct": metrics["teacher_forced"]["correct_bytes"],
                            "byte_total": metrics["teacher_forced"]["total_bytes"],
                        })

                    per_map = []
                    for map_id, map_examples in sorted(grouped.items()):
                        rows = [row for row in per_query if row["map_id"] == map_id]
                        byte_correct = sum(row["byte_correct"] for row in rows)
                        byte_total = sum(row["byte_total"] for row in rows)
                        per_map.append({
                            "map_id": map_id,
                            "map_sha256": map_examples[0].metadata["map_sha256"],
                            "queries": len(rows),
                            "exact_match": statistics.fmean(row["exact_match"] for row in rows),
                            "byte_accuracy": byte_correct / byte_total if byte_total else 0.0,
                        })

                    map_results[str(length)] = {"maps": per_map}
                    map_ci = cluster_bootstrap_mean_ci(
                        [item["exact_match"] for item in per_map],
                        seed=seed * 1009 + permutation * 31 + length,
                        replicates=args.bootstrap_replicates,
                    )
                    query_correct = sum(row["correct"] for row in per_query)
                    query_total = sum(row["total"] for row in per_query)
                    bucket_summary = {}
                    for bucket in ("early", "middle", "late"):
                        rows = [row for row in per_query if row["query_position_bucket"] == bucket]
                        bucket_correct = sum(row["correct"] for row in rows)
                        bucket_total = sum(row["total"] for row in rows)
                        bucket_summary[bucket] = {
                            "exact_match": bucket_correct / bucket_total if bucket_total else None,
                            "correct": bucket_correct,
                            "total": bucket_total,
                        }
                    ood_summary[str(length)] = {
                        "query_exact_match": query_correct / query_total if query_total else 0.0,
                        "map_macro_exact_match": map_ci,
                        "by_query_position": bucket_summary,
                    }
                report = {
                    "protocol": "associative-retrieval-shared-map-v5-target-weighted",
                    "variant": variant, "seed": seed, "permutation_seed": permutation,
                    "trainable_parameters": params, "optimizer_steps": args.steps,
                    "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                    "stop_loss_weight": args.stop_loss_weight,
                    "first_target_loss": first_target_loss,
                    "final_target_loss": final_target_loss,
                    "first_stop_loss": first_stop_loss,
                    "final_stop_loss": final_stop_loss,
                    "train_count_actual": len(train),
                    "ood_maps_per_length": args.ood_maps_per_length,
                    "ood_queries_per_map": args.ood_queries_per_map,
                    "train_unique_maps": len({x.metadata["map_id"] for x in train}),
                    "train_unique_map_hashes": len({x.metadata["map_sha256"] for x in train}),
                    "ood_unique_map_hashes": {
                        str(length): len({x.metadata["map_sha256"] for x in group})
                        for length, group in evaluations.items()
                    },
                    "train": train_metrics,
                    "train_fit_gate_passed": train_metrics["exact_match"] == 1.0,
                    "ood": ood_summary,
                    "ood_map_results": map_results,
                    "first_loss": first_loss, "final_loss": final_loss,
                    "elapsed_seconds": time.perf_counter() - started,
                }
                stem = f"{variant}-seed-{seed}-perm-{permutation}"
                torch.save(
                    {"model": model.state_dict(), "variant": variant,
                     "seed": seed, "permutation": permutation},
                    args.output_dir / f"{stem}.pt",
                )
                (args.output_dir / f"{stem}.json").write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8"
                )
                reports.append(report)
                print(json.dumps({
                    "variant": variant, "seed": seed, "permutation": permutation,
                    "train_exact": train_metrics["exact_match"],
                    "ood16_map_mean": ood_summary["16"]["map_macro_exact_match"]["mean"],
                    "ood24_map_mean": ood_summary["24"]["map_macro_exact_match"]["mean"],
                    "train_fit_gate_passed": report["train_fit_gate_passed"],
                }), flush=True)
    summary = {
        "protocol": "associative-retrieval-shared-map-v5-target-weighted",
        "cell_count": len(reports),
        "train_fit_gate_passed_cells": sum(r["train_fit_gate_passed"] for r in reports),
        "variants": {},
    }
    for variant in args.variants:
        subset = [r for r in reports if r["variant"] == variant]
        summary["variants"][variant] = {
            "cell_count": len(subset),
            "train_fit_gate_passed_cells": sum(r["train_fit_gate_passed"] for r in subset),
            "train_exact_mean": statistics.fmean(r["train"]["exact_match"] for r in subset),
            "ood16_map_macro_mean": statistics.fmean(
                r["ood"]["16"]["map_macro_exact_match"]["mean"] for r in subset
            ),
            "ood24_map_macro_mean": statistics.fmean(
                r["ood"]["24"]["map_macro_exact_match"]["mean"] for r in subset
            ),
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
