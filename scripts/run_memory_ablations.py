"""Run controlled read-mode and memory-capacity ablations for candidate B."""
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
from agi_ai.copy_lookup import build_copy_lookup_splits
from agi_ai.foundation_memory import FoundationMemoryModel, MEMORY_PARAMETER_BUDGET
from agi_ai.symbolic_oracle import solve_example

VARIANTS = {
    "learned-cap256": ("learned", 256),
    "no-read-cap256": ("disabled", 256),
    "shuffled-values-cap256": ("shuffled_values", 256),
    "learned-cap1": ("learned", 1),
    "learned-cap2": ("learned", 2),
    "learned-cap3": ("learned", 3),
    "learned-cap8": ("learned", 8),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 71, 101])
    parser.add_argument("--permutations", nargs="+", type=int, default=[101, 202, 303])
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-new-bytes", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/memory-ablations"))
    args = parser.parse_args()
    if not args.variants or not args.seeds or not args.permutations:
        raise SystemExit("variants, seeds, and permutations must be non-empty")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.permutations)) != len(args.permutations):
        raise SystemExit("seeds and permutations must be unique")
    if min(args.steps, args.batch_size, args.max_new_bytes) < 1:
        raise SystemExit("steps, batch size, and decode cap must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    reports: list[dict] = []
    for variant in args.variants:
        read_mode, capacity = VARIANTS[variant]
        for permutation_seed in args.permutations:
            train, ood = build_copy_lookup_splits(permutation_seed, 8)
            if not all(solve_example(example) == example.target for example in train + ood):
                raise RuntimeError("symbolic Oracle failed")
            for seed in args.seeds:
                random.seed(seed + permutation_seed)
                torch.manual_seed(seed)
                model = FoundationMemoryModel(
                    memory_capacity=capacity,
                    memory_read_mode=read_mode,
                ).to(device)
                parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                if parameter_count != MEMORY_PARAMETER_BUDGET:
                    raise RuntimeError(f"parameter budget mismatch: {parameter_count}")
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
                started = time.perf_counter()
                model.train()
                first_loss = None
                final_loss = None
                for step in range(1, args.steps + 1):
                    batch = random.choices(train, k=args.batch_size)
                    loss = torch.stack([
                        example_loss(model, example, device) for example in batch
                    ]).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    value = float(loss.detach().cpu())
                    if first_loss is None:
                        first_loss = value
                    final_loss = value
                train_metrics = evaluate(model, train, device, args.max_new_bytes)
                ood_metrics = evaluate(model, ood, device, args.max_new_bytes)
                elapsed = time.perf_counter() - started
                report = {
                    "protocol": "candidate-b-memory-ablation-v1",
                    "variant": variant,
                    "memory_read_mode": read_mode,
                    "memory_capacity": capacity,
                    "seed": seed,
                    "permutation_seed": permutation_seed,
                    "trainable_parameters": parameter_count,
                    "optimizer_steps": args.steps,
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "max_new_bytes": args.max_new_bytes,
                    "oracle_train_exact_match": 1.0,
                    "oracle_ood_exact_match": 1.0,
                    "first_loss_nats_per_target_byte": first_loss,
                    "final_loss_nats_per_target_byte": final_loss,
                    "train": train_metrics,
                    "ood": ood_metrics,
                    "elapsed_seconds": elapsed,
                    "train_fit_gate_passed": train_metrics["exact_match"] == 1.0,
                    "warning": "Synthetic memory ablation; not an AGI evaluation.",
                }
                stem = f"{variant}-seed-{seed}-perm-{permutation_seed}"
                torch.save(
                    {"model": model.state_dict(), "variant": variant, "seed": seed,
                     "permutation_seed": permutation_seed},
                    args.output_dir / f"{stem}.pt",
                )
                (args.output_dir / f"{stem}.json").write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8"
                )
                reports.append(report)
                print(json.dumps({
                    "variant": variant, "seed": seed, "permutation_seed": permutation_seed,
                    "train_exact": train_metrics["exact_match"],
                    "ood_exact": ood_metrics["exact_match"],
                    "elapsed_seconds": elapsed,
                }), flush=True)

    summary = {
        "protocol": "candidate-b-memory-ablation-v1",
        "variants": {},
        "seeds": args.seeds,
        "permutations": args.permutations,
        "examples_per_split": 8,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_new_bytes": args.max_new_bytes,
        "report_count": len(reports),
    }
    for variant in args.variants:
        subset = [r for r in reports if r["variant"] == variant]
        summary["variants"][variant] = {
            "train_exact_match_mean": statistics.fmean(r["train"]["exact_match"] for r in subset),
            "ood_exact_match_mean": statistics.fmean(r["ood"]["exact_match"] for r in subset),
            "train_fit_gate_passed_cells": sum(r["train_fit_gate_passed"] for r in subset),
            "cell_count": len(subset),
            "mean_elapsed_seconds": statistics.fmean(r["elapsed_seconds"] for r in subset),
            "mean_final_loss": statistics.fmean(r["final_loss_nats_per_target_byte"] for r in subset),
            "per_permutation": {
                str(permutation): {
                    "ood_exact_match_mean": statistics.fmean(
                        r["ood"]["exact_match"] for r in subset
                        if r["permutation_seed"] == permutation
                    )
                }
                for permutation in args.permutations
            },
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
