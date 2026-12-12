"""Compare recurrent and memory candidates on long-context associative retrieval."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from train_task_model import evaluate, example_loss

from agi_ai.associative_retrieval import build_associative_retrieval_splits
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
POSITION_BUCKETS = ("early", "middle", "late")

def build_model(variant: str) -> nn.Module:
    kind, capacity, read_mode = VARIANTS[variant]
    if kind == "a":
        return FoundationModel()
    return FoundationMemoryModel(memory_capacity=capacity, memory_read_mode=read_mode)

def evaluate_position_buckets(model: nn.Module, examples: list, device: torch.device) -> dict[str, dict]:
    grouped = {bucket: [item for item in examples if item.metadata["query_position_bucket"] == bucket] for bucket in POSITION_BUCKETS}
    return {bucket: evaluate(model, items, device, max_new_bytes=2) for bucket, items in grouped.items() if items}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--permutations", nargs="+", type=int, default=[101, 202])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--train-count", type=int, default=24)
    parser.add_argument("--eval-count", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/associative-retrieval"))
    args = parser.parse_args()
    if not args.variants or not args.seeds or not args.permutations:
        raise SystemExit("variants, seeds, and permutations must be non-empty")
    if min(args.steps, args.batch_size, args.train_count, args.eval_count) < 1:
        raise SystemExit("steps, batch, and sample counts must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict] = []
    for variant in args.variants:
        for permutation in args.permutations:
            train, evaluations = build_associative_retrieval_splits(permutation, args.train_count, args.eval_count)
            all_examples = train + [item for group in evaluations.values() for item in group]
            if not all(solve_example(item) == item.target for item in all_examples):
                raise RuntimeError("symbolic Oracle failed")
            if any(len(item.target.encode("utf-8")) != 1 for item in all_examples):
                raise RuntimeError("all retrieval targets must be exactly one UTF-8 byte")
            for seed in args.seeds:
                random.seed(seed + permutation)
                torch.manual_seed(seed)
                model = build_model(variant)
                model.train()
                params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                expected = PARAMETER_BUDGET if variant == "recurrent-a" else MEMORY_PARAMETER_BUDGET
                if params != expected or params != 129_600:
                    raise RuntimeError(f"parameter mismatch for {variant}: {params}")
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
                started = time.perf_counter()
                first_loss = final_loss = None
                for _ in range(args.steps):
                    batch = random.choices(train, k=args.batch_size)
                    loss = torch.stack([example_loss(model, item, torch.device("cpu")) for item in batch]).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    value = float(loss.detach())
                    first_loss = value if first_loss is None else first_loss
                    final_loss = value
                train_metrics = evaluate(model, train, torch.device("cpu"), max_new_bytes=2)
                train_positions = evaluate_position_buckets(model, train, torch.device("cpu"))
                eval_metrics = {}
                for length, examples in evaluations.items():
                    eval_metrics[str(length)] = {
                        "overall": evaluate(model, examples, torch.device("cpu"), max_new_bytes=2),
                        "by_query_position": evaluate_position_buckets(model, examples, torch.device("cpu")),
                    }
                report = {
                    "protocol": "associative-retrieval-shared-map-v3",
                    "variant": variant, "seed": seed, "permutation_seed": permutation,
                    "trainable_parameters": params, "optimizer_steps": args.steps,
                    "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                    "train_count_requested": args.train_count, "train_count_actual": len(train), "eval_count_requested_per_length": args.eval_count, "eval_count_actual": {length: len(group) for length, group in evaluations.items()}, "target_utf8_bytes": 1,
                    "train_fact_counts": [2, 4, 8], "ood_fact_counts": [16, 24],
                    "train_unique_maps": len({item.metadata["map_id"] for item in train}),
                    "ood_unique_maps": {length: len({item.metadata["map_id"] for item in group}) for length, group in evaluations.items()},
                    "queries_per_training_map": "every key exactly once",
                    "query_position_buckets": list(POSITION_BUCKETS),
                    "train": train_metrics, "train_by_query_position": train_positions,
                    "ood_by_fact_count": eval_metrics,
                    "train_fit_gate_passed": train_metrics["exact_match"] == 1.0,
                    "first_loss": first_loss, "final_loss": final_loss,
                    "elapsed_seconds": time.perf_counter() - started,
                }
                stem = f"{variant}-seed-{seed}-perm-{permutation}"
                torch.save({"model": model.state_dict(), "variant": variant, "seed": seed, "permutation": permutation}, args.output_dir / f"{stem}.pt")
                (args.output_dir / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                reports.append(report)
                print(json.dumps({"variant": variant, "seed": seed, "permutation": permutation,
                    "train_exact": train_metrics["exact_match"], "ood16": eval_metrics["16"]["overall"]["exact_match"],
                    "ood24": eval_metrics["24"]["overall"]["exact_match"], "train_fit_gate_passed": report["train_fit_gate_passed"]}), flush=True)
    summary = {"protocol": "associative-retrieval-shared-map-v3",
        "variant_count": len(args.variants), "cell_count": len(reports),
        "train_fit_gate_passed_cells": sum(r["train_fit_gate_passed"] for r in reports), "variants": {}}
    for variant in args.variants:
        subset = [r for r in reports if r["variant"] == variant]
        summary["variants"][variant] = {
            "cell_count": len(subset),
            "train_fit_gate_passed_cells": sum(r["train_fit_gate_passed"] for r in subset),
            "train_exact_mean": statistics.fmean(r["train"]["exact_match"] for r in subset),
            "ood16_exact_mean": statistics.fmean(r["ood_by_fact_count"]["16"]["overall"]["exact_match"] for r in subset),
            "ood24_exact_mean": statistics.fmean(r["ood_by_fact_count"]["24"]["overall"]["exact_match"] for r in subset),
            "train_query_position_exact_mean": {b: statistics.fmean(r["train_by_query_position"][b]["exact_match"] for r in subset if b in r["train_by_query_position"]) for b in POSITION_BUCKETS if any(b in r["train_by_query_position"] for r in subset)},
            "ood16_query_position_exact_mean": {b: statistics.fmean(r["ood_by_fact_count"]["16"]["by_query_position"][b]["exact_match"] for r in subset) for b in POSITION_BUCKETS},
            "ood24_query_position_exact_mean": {b: statistics.fmean(r["ood_by_fact_count"]["24"]["by_query_position"][b]["exact_match"] for r in subset) for b in POSITION_BUCKETS},
            "mean_elapsed_seconds": statistics.fmean(r["elapsed_seconds"] for r in subset)}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
