"""Matched dense-versus-sparse M-tier compute pilot for UAGI-024.

Measures actual forward/backward latency, throughput, memory, loss, and expert
loads under identical byte batches. This is a systems pilot, not a capability
benchmark; no quality/generalization conclusion follows from random-byte loss.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from agi_ai.scaled_foundation import ScaledRecurrentModel
from agi_ai.sparse_expert_foundation import SparseExpertFoundation

MODEL_FACTORIES = {
    "dense": ScaledRecurrentModel,
    "sparse": SparseExpertFoundation,
}


def _parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _loss(model: nn.Module, tokens: torch.Tensor, sparse: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    result = model(tokens[:, :-1], return_routing=True) if sparse else model(tokens[:, :-1])
    logits = result[0]
    routing = result[2] if sparse else None
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1)
    )
    return loss, routing


def benchmark_model(
    name: str,
    seed: int,
    device: torch.device,
    batch_size: int,
    sequence_length: int,
    warmup: int,
    iterations: int,
    learning_rate: float,
) -> dict[str, Any]:
    """Run the same synthetic next-byte workload for one model."""
    torch.manual_seed(seed)
    random.seed(seed)
    model = MODEL_FACTORIES[name]().to(device)
    sparse = name == "sparse"
    total_parameters = _parameter_count(model)
    active_parameters = (
        model.active_parameter_count() if sparse else total_parameters
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    data_generator = torch.Generator(device=device).manual_seed(seed)
    tokens = torch.randint(
        0, 256, (batch_size, sequence_length + 1), device=device, generator=data_generator
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup):
        loss, _ = _loss(model, tokens, sparse)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    step_times: list[float] = []
    losses: list[float] = []
    routing_total = torch.zeros(8, dtype=torch.long)
    model.train()
    for _ in range(iterations):
        started = time.perf_counter()
        loss, routing = _loss(model, tokens, sparse)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_times.append(time.perf_counter() - started)
        losses.append(float(loss.detach().cpu()))
        if routing is not None:
            routing_total += routing.detach().cpu()

    median_step = statistics.median(step_times)
    token_count = batch_size * sequence_length * iterations
    if device.type == "cuda":
        peak_memory = int(torch.cuda.max_memory_allocated(device))
    else:
        peak_memory = None
    result: dict[str, Any] = {
        "model": name,
        "seed": seed,
        "device": str(device),
        "total_trainable_parameters": total_parameters,
        "active_parameters_per_token": active_parameters,
        "active_fraction": active_parameters / total_parameters,
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "warmup_steps": warmup,
        "measured_steps": iterations,
        "median_train_step_seconds": median_step,
        "mean_train_step_seconds": statistics.fmean(step_times),
        "tokens_per_second": token_count / sum(step_times),
        "mean_training_loss_nats_per_byte": statistics.fmean(losses),
        "peak_cuda_memory_bytes": peak_memory,
        "routing_counts": routing_total.tolist() if sparse else None,
        "routing_dead_expert_fraction": (
            float((routing_total == 0).float().mean()) if sparse else None
        ),
        "routing_load_entropy_nats": (
            float(torch.distributions.Categorical(probs=(routing_total.float() / routing_total.sum().clamp_min(1))).entropy())
            if sparse else None
        ),
    }
    return result


def run_comparison(
    seed: int = 17,
    device_name: str = "cpu",
    batch_size: int = 2,
    sequence_length: int = 8,
    warmup: int = 1,
    iterations: int = 2,
    learning_rate: float = 3e-4,
) -> dict[str, Any]:
    """Run dense and sparse controls with a matched total parameter budget."""
    if batch_size < 1 or sequence_length < 2 or iterations < 1 or warmup < 0:
        raise ValueError("batch-size and iterations must be positive, sequence-length >= 2, warmup non-negative")
    device = torch.device(device_name)
    results = [
        benchmark_model(name, seed, device, batch_size, sequence_length, warmup, iterations, learning_rate)
        for name in ("dense", "sparse")
    ]
    budgets = {item["total_trainable_parameters"] for item in results}
    if len(budgets) != 1:
        raise RuntimeError(f"parameter budgets differ: {sorted(budgets)}")
    return {
        "protocol": "uagi-024-matched-byte-compute-pilot-v1",
        "seed": seed,
        "same_total_parameter_budget": budgets.pop(),
        "same_batch_and_token_exposure": True,
        "input_data_seeded_independently_of_model_initialization": True,
        "models": {item["model"]: item for item in results},
        "interpretation": (
            "Systems-only synthetic byte prediction pilot. Random-byte loss is not "
            "a cognitive metric; repeat across seeds/devices and evaluate task OOD "
            "separately before drawing architecture conclusions."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--output", type=Path, default=Path("experiments/uagi-024/comparison.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_comparison(
        seed=args.seed,
        device_name=args.device,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        warmup=args.warmup,
        iterations=args.iterations,
        learning_rate=args.learning_rate,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(args.output), "parameter_budget": report["same_total_parameter_budget"]}))


if __name__ == "__main__":
    main()
