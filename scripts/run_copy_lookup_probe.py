"""Run a tiny end-to-end copy task probe for historical A/B candidates."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from train_task_model import evaluate, example_loss, generate

from agi_ai.benchmark import build_copy_suite, build_symbol_copy_suite
from agi_ai.control_models import ByteGRUControl
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=("a", "b", "gru"), required=True)
    parser.add_argument("--suite", choices=("sequence", "symbol-composition"), default="sequence")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--examples", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/copy-probe"))
    return parser.parse_args()


def prediction_rows(model: nn.Module, examples, device: torch.device) -> list[dict[str, str]]:
    """Record literal generations so exact-match failures can be inspected."""
    return [
        {
            "prompt": item.prompt,
            "target": item.target,
            "prediction": generate(model, item.prompt, device, max_new_bytes=8),
        }
        for item in examples
    ]


def main() -> None:
    args = parse_args()
    if min(args.steps, args.examples) < 1:
        raise SystemExit("steps and examples must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    train, ood = (build_copy_suite(args.seed, args.examples) if args.suite == "sequence" else build_symbol_copy_suite(args.seed, args.examples))
    model: nn.Module = (FoundationModel() if args.candidate == "a" else FoundationMemoryModel() if args.candidate == "b" else ByteGRUControl())
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    initial_loss = float(torch.stack([
        example_loss(model, item, device) for item in train
    ]).mean().detach().cpu())
    started = time.perf_counter()
    model.train()
    for _ in range(args.steps):
        batch = random.choices(train, k=min(4, len(train)))
        losses = [example_loss(model, item, device) for item in batch]
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    train_metrics = evaluate(model, train, device, max_new_bytes=8)
    ood_metrics = evaluate(model, ood, device, max_new_bytes=8)
    train_predictions = prediction_rows(model, train, device)
    ood_predictions = prediction_rows(model, ood, device)
    final_loss = float(torch.stack([
        example_loss(model, item, device) for item in train
    ]).mean().detach().cpu())
    report = {
        "protocol": "copy-lookup-micro-v1" if args.suite == "sequence" else "symbol-copy-composition-v1",
        "suite": args.suite,
        "candidate": args.candidate,
        "seed": args.seed,
        "steps": args.steps,
        "examples_per_split": args.examples,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "initial_train_loss_nats_per_byte": initial_loss,
        "final_train_loss_nats_per_byte": final_loss,
        "train": train_metrics,
        "ood": ood_metrics,
        "train_predictions": train_predictions,
        "ood_predictions": ood_predictions,
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": "Micro-task diagnostic only; not a general capability result.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / f"candidate-{args.candidate}-seed-{args.seed}.json"
    checkpoint_path = args.output_dir / f"candidate-{args.candidate}-seed-{args.seed}.pt"
    torch.save({"model": model.state_dict(), "seed": args.seed, "candidate": args.candidate}, checkpoint_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "report": str(report_path),
        "checkpoint": str(checkpoint_path),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "train_exact_match": train_metrics["exact_match"],
        "ood_exact_match": ood_metrics["exact_match"],
    }), flush=True)


if __name__ == "__main__":
    main()
