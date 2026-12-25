"""Compare A/B, parameter-matched GRU, and MLP on compositional copy lookup."""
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

from agi_ai.control_models import ParameterMatchedGRU, ParameterMatchedMLP
from agi_ai.copy_lookup import build_copy_lookup_splits
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel
from agi_ai.symbolic_oracle import solve_example

MODEL_FACTORIES = {
    "a": FoundationModel,
    "b": FoundationMemoryModel,
    "gru": ParameterMatchedGRU,
    "mlp": ParameterMatchedMLP,
}
PARAMETER_BUDGET = 129_600


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", choices=tuple(MODEL_FACTORIES), default=list(MODEL_FACTORIES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 71, 101])
    parser.add_argument("--permutations", nargs="+", type=int, default=[101, 202, 303])
    parser.add_argument("--examples-per-split", type=int, default=8)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-new-bytes", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/copy-lookup-controls"))
    args = parser.parse_args()
    if not args.candidates or not args.seeds or not args.permutations:
        raise SystemExit("candidates, seeds, and permutations must be non-empty")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.permutations)) != len(args.permutations):
        raise SystemExit("seeds and permutations must be unique")
    if min(args.examples_per_split, args.steps, args.batch_size, args.max_new_bytes) < 1:
        raise SystemExit("all counts must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    reports: list[dict] = []
    for candidate in args.candidates:
        for permutation_seed in args.permutations:
            train, ood = build_copy_lookup_splits(permutation_seed, args.examples_per_split)
            if not all(solve_example(example) == example.target for example in train + ood):
                raise RuntimeError("symbolic Oracle failed for a data permutation")
            for seed in args.seeds:
                random.seed(seed + permutation_seed)
                torch.manual_seed(seed)
                model: nn.Module = MODEL_FACTORIES[candidate]()
                model.to(device)
                parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                if parameter_count != PARAMETER_BUDGET:
                    raise RuntimeError(
                        f"{candidate} parameter count {parameter_count} != {PARAMETER_BUDGET}"
                    )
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
                    if step == 1 or step % 100 == 0 or step == args.steps:
                        print(json.dumps({
                            "candidate": candidate,
                            "seed": seed,
                            "permutation_seed": permutation_seed,
                            "step": step,
                            "loss_nats_per_target_byte": value,
                        }), flush=True)

                train_metrics = evaluate(model, train, device, args.max_new_bytes)
                ood_metrics = evaluate(model, ood, device, args.max_new_bytes)
                elapsed = time.perf_counter() - started
                stem = f"candidate-{candidate}-seed-{seed}-perm-{permutation_seed}"
                report = {
                    "protocol": "compositional-copy-lookup-controls-v1",
                    "candidate": candidate,
                    "seed": seed,
                    "permutation_seed": permutation_seed,
                    "trainable_parameters": parameter_count,
                    "train_symbols": [example.target for example in train],
                    "ood_symbols": [example.target for example in ood],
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
                    "warning": "Synthetic compositional copy control; not an AGI evaluation.",
                }
                torch.save(
                    {"model": model.state_dict(), "candidate": candidate,
                     "seed": seed, "permutation_seed": permutation_seed},
                    args.output_dir / f"{stem}.pt",
                )
                (args.output_dir / f"{stem}.json").write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8"
                )
                reports.append(report)

    summary = {
        "protocol": "compositional-copy-lookup-controls-v1",
        "candidates": {},
        "seeds": args.seeds,
        "permutations": args.permutations,
        "examples_per_split": args.examples_per_split,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_new_bytes": args.max_new_bytes,
        "report_count": len(reports),
    }
    for candidate in args.candidates:
        subset = [report for report in reports if report["candidate"] == candidate]
        summary["candidates"][candidate] = {
            "train_exact_match_mean": statistics.fmean(r["train"]["exact_match"] for r in subset),
            "ood_exact_match_mean": statistics.fmean(r["ood"]["exact_match"] for r in subset),
            "train_byte_accuracy_mean": statistics.fmean(
                r["train"]["teacher_forced"]["byte_accuracy"] for r in subset
            ),
            "ood_byte_accuracy_mean": statistics.fmean(
                r["ood"]["teacher_forced"]["byte_accuracy"] for r in subset
            ),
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
