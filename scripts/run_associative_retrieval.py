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
from agi_ai.foundation import FoundationModel, PARAMETER_BUDGET
from agi_ai.foundation_memory import FoundationMemoryModel, MEMORY_PARAMETER_BUDGET
from agi_ai.symbolic_oracle import solve_example

VARIANTS = {
    "recurrent-a": ("a", 0, "learned"),
    "memory-b-cap64": ("b", 64, "learned"),
    "memory-b-cap256": ("b", 256, "learned"),
    "memory-b-no-read": ("b", 256, "disabled"),
    "memory-b-shuffled": ("b", 256, "shuffled_values"),
}


def build_model(variant: str) -> nn.Module:
    kind, capacity, read_mode = VARIANTS[variant]
    if kind == "a":
        return FoundationModel()
    return FoundationMemoryModel(memory_capacity=capacity, memory_read_mode=read_mode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--permutations", nargs="+", type=int, default=[101, 202])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--train-count", type=int, default=96)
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
            train, evaluations = build_associative_retrieval_splits(
                permutation, args.train_count, args.eval_count
            )
            all_examples = train + [
                item for examples in evaluations.values() for item in examples
            ]
            if not all(solve_example(item) == item.target for item in all_examples):
                raise RuntimeError("symbolic Oracle failed")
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
                first_loss = None
                final_loss = None
                for _ in range(args.steps):
                    batch = random.choices(train, k=args.batch_size)
                    loss = torch.stack([
                        example_loss(model, item, torch.device("cpu")) for item in batch
                    ]).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    value = float(loss.detach())
                    first_loss = value if first_loss is None else first_loss
                    final_loss = value
                train_metrics = evaluate(model, train, torch.device("cpu"), max_new_bytes=4)
                eval_metrics = {
                    str(length): evaluate(
                        model, examples, torch.device("cpu"), max_new_bytes=4
                    )
                    for length, examples in evaluations.items()
                }
                report = {
                    "protocol": "associative-retrieval-context-extrapolation-v1",
                    "variant": variant,
                    "seed": seed,
                    "permutation_seed": permutation,
                    "trainable_parameters": params,
                    "optimizer_steps": args.steps,
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "train_fact_counts": [2, 4, 8],
                    "ood_fact_counts": [16, 24],
                    "train": train_metrics,
                    "ood_by_fact_count": eval_metrics,
                    "train_fit_gate_passed": train_metrics["exact_match"] == 1.0,
                    "first_loss": first_loss,
                    "final_loss": final_loss,
                    "elapsed_seconds": time.perf_counter() - started,
                }
                stem = f"{variant}-seed-{seed}-perm-{permutation}"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "variant": variant,
                        "seed": seed,
                        "permutation": permutation,
                    },
                    args.output_dir / f"{stem}.pt",
                )
                (args.output_dir / f"{stem}.json").write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8"
                )
                reports.append(report)
                print(json.dumps({
                    "variant": variant,
                    "seed": seed,
                    "permutation": permutation,
                    "train_exact": train_metrics["exact_match"],
                    "ood16": eval_metrics["16"]["exact_match"],
                    "ood24": eval_metrics["24"]["exact_match"],
                }), flush=True)

    summary = {
        "protocol": "associative-retrieval-context-extrapolation-v1",
        "variant_count": len(args.variants),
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
            "ood16_exact_mean": statistics.fmean(
                r["ood_by_fact_count"]["16"]["exact_match"] for r in subset
            ),
            "ood24_exact_mean": statistics.fmean(
                r["ood_by_fact_count"]["24"]["exact_match"] for r in subset
            ),
            "mean_elapsed_seconds": statistics.fmean(r["elapsed_seconds"] for r in subset),
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
