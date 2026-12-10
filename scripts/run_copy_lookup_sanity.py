"""Run the minimal single-symbol copy/lookup trainer sanity experiment."""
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
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel
from agi_ai.symbolic_oracle import solve_example


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", choices=("a", "b"), default=["a", "b"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--examples-per-split", type=int, default=8)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-new-bytes", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/copy-lookup"))
    args = parser.parse_args()
    if not args.candidates or not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("candidates and unique seeds must be non-empty")
    if min(args.examples_per_split, args.steps, args.batch_size, args.max_new_bytes) < 1:
        raise SystemExit("all counts must be positive")
    if args.examples_per_split > 13:
        raise SystemExit("examples-per-split cannot exceed 13")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []

    for candidate in args.candidates:
        for seed in args.seeds:
            random.seed(seed)
            torch.manual_seed(seed)
            train, ood = build_copy_lookup_splits(seed, args.examples_per_split)
            if not all(solve_example(x) == x.target for x in train + ood):
                raise RuntimeError("symbolic oracle failed")
            model: nn.Module = FoundationModel() if candidate == "a" else FoundationMemoryModel()
            model.to(torch.device("cpu"))
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
            started = time.perf_counter()
            model.train()
            first_loss = None
            for step in range(1, args.steps + 1):
                batch = random.choices(train, k=args.batch_size)
                loss = torch.stack([
                    example_loss(model, item, torch.device("cpu")) for item in batch
                ]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                value = float(loss.detach().cpu())
                if first_loss is None:
                    first_loss = value
                if step == 1 or step % 100 == 0 or step == args.steps:
                    print(json.dumps({"candidate": candidate, "seed": seed, "step": step, "loss": value}), flush=True)

            train_metrics = evaluate(model, train, torch.device("cpu"), args.max_new_bytes)
            ood_metrics = evaluate(model, ood, torch.device("cpu"), args.max_new_bytes)
            elapsed = time.perf_counter() - started
            report = {
                "protocol": "single-symbol-copy-lookup-sanity-v1",
                "candidate": candidate,
                "seed": seed,
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "train_symbols": [x.target for x in train],
                "ood_symbols": [x.target for x in ood],
                "oracle_train_exact_match": 1.0,
                "oracle_ood_exact_match": 1.0,
                "optimizer_steps": args.steps,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "train": train_metrics,
                "ood": ood_metrics,
                "elapsed_seconds": elapsed,
                "first_loss_nats_per_target_byte": first_loss,
                "warning": "Synthetic trainer sanity check, not AGI evidence.",
            }
            stem = f"candidate-{candidate}-seed-{seed}"
            torch.save({"model": model.state_dict(), "candidate": candidate, "seed": seed}, args.output_dir / f"{stem}.pt")
            (args.output_dir / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            reports.append(report)

    summary = {"protocol": "single-symbol-copy-lookup-sanity-v1", "report_count": len(reports), "seeds": args.seeds, "candidates": {}}
    for candidate in args.candidates:
        subset = [x for x in reports if x["candidate"] == candidate]
        summary["candidates"][candidate] = {
            "train_exact_match_mean": statistics.fmean(x["train"]["exact_match"] for x in subset),
            "ood_exact_match_mean": statistics.fmean(x["ood"]["exact_match"] for x in subset),
            "train_byte_accuracy_mean": statistics.fmean(x["train"]["teacher_forced"]["byte_accuracy"] for x in subset),
            "ood_byte_accuracy_mean": statistics.fmean(x["ood"]["teacher_forced"]["byte_accuracy"] for x in subset),
            "mean_elapsed_seconds": statistics.fmean(x["elapsed_seconds"] for x in subset),
        }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
