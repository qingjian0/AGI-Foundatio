"""Train and evaluate both candidates across a staged retrieval curriculum."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from train_task_model import evaluate, example_loss

from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel
from agi_ai.retrieval_curriculum import build_retrieval_curriculum


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", choices=("a", "b"), default=["a", "b"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--stages", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--examples-per-split", type=int, default=8)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-new-bytes", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/retrieval-curriculum"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.candidates or not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("candidates and unique seeds must be non-empty")
    if not args.stages or any(stage not in range(4) for stage in args.stages):
        raise SystemExit("stages must be selected from 0, 1, 2, 3")
    if min(args.examples_per_split, args.steps, args.batch_size, args.max_new_bytes) < 1:
        raise SystemExit("example, step, batch, and generation counts must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    reports: list[dict] = []

    for stage in args.stages:
        for candidate in args.candidates:
            for seed in args.seeds:
                random.seed(seed)
                torch.manual_seed(seed)
                train = build_retrieval_curriculum(
                    seed, args.examples_per_split, "train", stage
                )
                ood = build_retrieval_curriculum(
                    seed, args.examples_per_split, "ood", stage
                )
                model: nn.Module = (
                    FoundationModel() if candidate == "a" else FoundationMemoryModel()
                )
                model.to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
                started = time.perf_counter()
                model.train()
                first_loss = None
                final_loss = None

                for step in range(1, args.steps + 1):
                    batch = random.choices(train, k=args.batch_size)
                    losses = [example_loss(model, item, device) for item in batch]
                    loss = torch.stack(losses).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    value = float(loss.detach().cpu())
                    if first_loss is None:
                        first_loss = value
                    final_loss = value
                    if step == 1 or step % 50 == 0 or step == args.steps:
                        print(json.dumps({
                            "stage": stage,
                            "candidate": candidate,
                            "seed": seed,
                            "step": step,
                            "loss_nats_per_target_byte": value,
                        }), flush=True)

                train_metrics = evaluate(model, train, device, args.max_new_bytes)
                ood_metrics = evaluate(model, ood, device, args.max_new_bytes)
                elapsed = time.perf_counter() - started
                stem = f"stage-{stage}-candidate-{candidate}-seed-{seed}"
                report = {
                    "protocol": "staged-synthetic-retrieval-curriculum-v1",
                    "stage": stage,
                    "stage_description": [
                        "single fact",
                        "target plus two distractors",
                        "target plus eight distractors, randomized target position",
                        "target plus eight fully shuffled facts",
                    ][stage],
                    "candidate": candidate,
                    "seed": seed,
                    "trainable_parameters": sum(
                        parameter.numel() for parameter in model.parameters()
                        if parameter.requires_grad
                    ),
                    "train_examples": len(train),
                    "ood_examples": len(ood),
                    "optimizer_steps": args.steps,
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "first_loss_nats_per_target_byte": first_loss,
                    "final_loss_nats_per_target_byte": final_loss,
                    "train": train_metrics,
                    "ood": ood_metrics,
                    "elapsed_seconds": elapsed,
                    "warning": "Synthetic staged diagnostic; not evidence of general intelligence.",
                }
                torch.save(
                    {"model": model.state_dict(), "stage": stage, "candidate": candidate,
                     "seed": seed},
                    args.output_dir / f"{stem}.pt",
                )
                (args.output_dir / f"{stem}.json").write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8"
                )
                reports.append(report)
                print(json.dumps({
                    "stage": stage,
                    "candidate": candidate,
                    "seed": seed,
                    "train_exact_match": train_metrics["exact_match"],
                    "ood_exact_match": ood_metrics["exact_match"],
                    "elapsed_seconds": elapsed,
                }), flush=True)

    grouped: dict[str, dict] = defaultdict(dict)
    for stage in args.stages:
        for candidate in args.candidates:
            subset = [r for r in reports if r["stage"] == stage and r["candidate"] == candidate]
            grouped[candidate][str(stage)] = {
                "train_exact_match_mean": statistics.fmean(r["train"]["exact_match"] for r in subset),
                "ood_exact_match_mean": statistics.fmean(r["ood"]["exact_match"] for r in subset),
                "train_byte_accuracy_mean": statistics.fmean(
                    r["train"]["teacher_forced"]["byte_accuracy"] for r in subset
                ),
                "ood_byte_accuracy_mean": statistics.fmean(
                    r["ood"]["teacher_forced"]["byte_accuracy"] for r in subset
                ),
                "mean_elapsed_seconds": statistics.fmean(r["elapsed_seconds"] for r in subset),
                "per_seed": subset,
            }

    summary = {
        "protocol": "staged-synthetic-retrieval-curriculum-v1",
        "seeds": args.seeds,
        "stages": args.stages,
        "examples_per_split": args.examples_per_split,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_new_bytes": args.max_new_bytes,
        "candidates": grouped,
        "report_count": len(reports),
        "warning": "Synthetic staged diagnostic; not evidence of general intelligence.",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
