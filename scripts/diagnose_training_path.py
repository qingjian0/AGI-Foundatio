# ruff: noqa: I001
"""Minimal one-example overfit probe for the byte-model training path.

This is an optimization/alignment sanity check, not a cognitive benchmark.
A model should learn the fixed completion "A" after the one-byte prompt "Q".
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn  # noqa: E402

from agi_ai.benchmark import TaskExample  # noqa: E402
from scripts.train_task_model import example_loss, generate  # noqa: E402
from agi_ai.foundation import FoundationModel  # noqa: E402
from agi_ai.foundation_memory import FoundationMemoryModel  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=("a", "b"), required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    model: nn.Module = FoundationModel() if args.candidate == "a" else FoundationMemoryModel()
    model.to(device)
    example = TaskExample(
        task="optimization_sanity",
        split="train",
        prompt="Q",
        target="A",
        metadata={},
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    initial_loss = float(example_loss(model, example, device).detach())
    last_grad_norm = 0.0
    for step in range(1, args.steps + 1):
        loss = example_loss(model, example, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        last_grad_norm = float(grad_norm.detach())
        optimizer.step()
        if step in (1, 10, 50, 100, args.steps):
            print(json.dumps({
                "candidate": args.candidate,
                "step": step,
                "loss": float(loss.detach()),
                "gradient_norm_before_clip": last_grad_norm,
            }), flush=True)

    final_loss = float(example_loss(model, example, device).detach())
    prediction = generate(model, example.prompt, device, max_new_bytes=4)
    result = {
        "candidate": args.candidate,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "initial_teacher_forced_loss": initial_loss,
        "final_teacher_forced_loss": final_loss,
        "loss_reduction": initial_loss - final_loss,
        "final_gradient_norm_before_clip": last_grad_norm,
        "prompt": example.prompt,
        "expected": example.target,
        "predicted": prediction,
        "exact_match": prediction == example.target,
        "warning": "One-example optimization sanity check only; not evidence of cognitive ability.",
    }
    print(json.dumps(result, indent=2), flush=True)
    if not torch.isfinite(torch.tensor(final_loss)) or final_loss >= initial_loss:
        raise SystemExit("optimization sanity check failed: loss did not decrease")


if __name__ == "__main__":
    main()
