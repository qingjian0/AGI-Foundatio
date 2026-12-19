"""Measure one full-context AdamW update for a matched 100M family reference."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

# Direct execution sets sys.path[0] to scripts/, not the repository root.
# Add the root explicitly so the shared runtime module is importable in CI.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from scripts.smoke_test_agi_100m_family_runtime import DEFAULT_PLAN, FACTORIES


def peak_rss_bytes() -> int:
    """Return process peak resident set size in bytes."""
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def optimizer_state_summary(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Count optimizer-state tensors and bytes by state key."""
    bytes_by_key: dict[str, int] = {}
    tensors_by_key: dict[str, int] = {}
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                bytes_by_key[key] = bytes_by_key.get(key, 0) + (
                    value.numel() * value.element_size()
                )
                tensors_by_key[key] = tensors_by_key.get(key, 0) + 1
    return {
        "state_tensor_count": sum(tensors_by_key.values()),
        "state_tensors_by_key": dict(sorted(tensors_by_key.items())),
        "state_bytes_by_key": dict(sorted(bytes_by_key.items())),
        "total_state_tensor_bytes": sum(bytes_by_key.values()),
    }


def profile_optimizer_step(
    candidate_id: str,
    *,
    sequence_length: int,
    threads: int,
    device: str = "cpu",
    plan_path: Path = DEFAULT_PLAN,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
) -> dict[str, Any]:
    """Run one deterministic AdamW update after a full-context causal-LM loss."""
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")
    if threads < 1:
        raise ValueError("threads must be positive")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning_rate must be positive and weight_decay non-negative")

    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Select a GPU runtime.")

    def timestamp() -> float:
        # Wait for work on all streams before reading the host clock.
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    specification = next(
        (row for row in plan["candidates"] if row["candidate_id"] == candidate_id),
        None,
    )
    if specification is None:
        raise ValueError(f"unknown 100M candidate ID: {candidate_id}")

    context_length = int(plan["shared_training_contract"]["context_length"])
    if sequence_length != context_length:
        raise ValueError(
            f"this gate requires the shared full context length {context_length}"
        )

    family = specification["family"]
    candidate = {
        "candidate_id": candidate_id,
        "family": family,
        "parameter_target": int(specification["parameter_target"]),
        "parameter_tolerance_pct": float(specification["parameter_tolerance_pct"]),
        "factors": specification["factors"],
    }

    torch.set_num_threads(threads)
    torch.manual_seed(17)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rss_before_model = peak_rss_bytes()
    initialization_started = timestamp()
    model = FACTORIES[family](candidate).to(device=device)
    initialization_seconds = timestamp() - initialization_started

    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    parameter_count = sum(parameter.numel() for parameter in parameters)
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in parameters
    )
    formula_parameters = int(model.solution.trainable_parameters_formula)
    expected_parameters = int(specification["expected"]["trainable_parameters"])
    if parameter_count != formula_parameters or parameter_count != expected_parameters:
        raise AssertionError(
            f"{candidate_id}: formula={formula_parameters:,}, "
            f"actual={parameter_count:,}, expected={expected_parameters:,}"
        )

    token_ids = (
        torch.arange(sequence_length + 1, dtype=torch.long).unsqueeze(0) + 17
    ).remainder(256).to(device)
    inputs = token_ids[:, :-1]
    targets = token_ids[:, 1:]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
        foreach=False,
    )
    optimizer.zero_grad(set_to_none=True)

    forward_started = timestamp()
    logits = model(inputs)
    forward_seconds = timestamp() - forward_started
    if not isinstance(logits, torch.Tensor):
        raise TypeError("family model must return a logits tensor")
    if tuple(logits.shape) != (1, sequence_length, 256):
        raise AssertionError(f"unexpected logits shape: {tuple(logits.shape)}")
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("model produced non-finite logits")

    loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("model produced a non-finite next-byte loss")

    backward_started = timestamp()
    loss.backward()
    backward_seconds = timestamp() - backward_started

    missing_gradients = sum(parameter.grad is None for parameter in parameters)
    nonfinite_gradients = sum(
        parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
        for parameter in parameters
    )
    if missing_gradients:
        raise AssertionError(
            f"{candidate_id}: {missing_gradients} trainable tensors lack gradients"
        )
    if nonfinite_gradients:
        raise FloatingPointError(
            f"{candidate_id}: {nonfinite_gradients} trainable tensors have non-finite gradients"
        )
    gradient_bytes = sum(
        parameter.grad.numel() * parameter.grad.element_size()
        for parameter in parameters
        if parameter.grad is not None
    )

    probe_before = float(model.embedding.weight[17, 0].detach())
    peak_rss_before_optimizer_step = peak_rss_bytes()
    optimizer_started = timestamp()
    optimizer.step()
    optimizer_step_seconds = timestamp() - optimizer_started
    update_wall_seconds = timestamp() - forward_started
    probe_after = float(model.embedding.weight[17, 0].detach())
    parameter_probe_changed = probe_before != probe_after
    if not parameter_probe_changed:
        raise AssertionError(f"{candidate_id}: sampled model parameter did not change")

    nonfinite_parameters = sum(
        not bool(torch.isfinite(parameter).all()) for parameter in parameters
    )
    if nonfinite_parameters:
        raise FloatingPointError(
            f"{candidate_id}: {nonfinite_parameters} parameters became non-finite"
        )

    state_summary = optimizer_state_summary(optimizer)
    nonfinite_optimizer_state = 0
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                nonfinite_optimizer_state += not bool(torch.isfinite(value).all())
    if nonfinite_optimizer_state:
        raise FloatingPointError(
            f"{candidate_id}: {nonfinite_optimizer_state} optimizer-state tensors are non-finite"
        )

    return {
        "schema_version": "agi-100m-family-optimizer-step-v1",
        "status": "passed",
        "candidate_id": candidate_id,
        "family": family,
        "device": device,
        "device_name": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "cuda_version": torch.version.cuda if device == "cuda" else None,
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated() if device == "cuda" else None
        ),
        "peak_cuda_reserved_bytes": (
            torch.cuda.max_memory_reserved() if device == "cuda" else None
        ),
        "seed": 17,
        "precision": str(parameters[0].dtype),
        "tokenizer": plan["shared_training_contract"]["tokenizer"],
        "update_wall_seconds": update_wall_seconds,
        "target_bytes_per_second": sequence_length / update_wall_seconds,
        "timing_scope": (
            "First forward through first AdamW step including loss and pre-step checks. "
            "Excludes model setup and post-step checks. GPU memory includes setup and checks."
        ),
        "torch_version": torch.__version__,
        "threads": threads,
        "batch_size": 1,
        "sequence_length": sequence_length,
        "trainable_parameters": parameter_count,
        "formula_parameters": formula_parameters,
        "trainable_tensor_count": len(parameters),
        "finite_gradient_tensor_count": len(parameters) - missing_gradients,
        "finite_gradients": True,
        "loss_nats_per_byte": float(loss.detach()),
        "optimizer": {
            "name": "AdamW",
            "learning_rate": learning_rate,
            "betas": [0.9, 0.95],
            "weight_decay": weight_decay,
            "foreach": False,
            "steps": 1,
        },
        "parameter_bytes": parameter_bytes,
        "gradient_bytes": gradient_bytes,
        "optimizer_state": state_summary,
        "optimizer_state_finite": True,
        "parameter_probe_changed": parameter_probe_changed,
        "model_initialization_seconds": initialization_seconds,
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "optimizer_step_seconds": optimizer_step_seconds,
        "peak_rss_bytes_before_model": rss_before_model,
        "peak_rss_bytes_before_optimizer_step": peak_rss_before_optimizer_step,
        "peak_rss_bytes_after_optimizer_step": peak_rss_bytes(),
        "optimizer_step_included": True,
        "formal_training_runs": 0,
        "evidence_boundary": (
            "single synthetic full-context AdamW engineering smoke; "
            "not a matched-budget training run or learning-curve result"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = profile_optimizer_step(
        args.candidate_id,
        sequence_length=args.sequence_length,
        threads=args.threads,
        device=args.device,
        plan_path=args.plan,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + chr(10),
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps({
        "status": report["status"],
        "candidate_id": report["candidate_id"],
        "forward_seconds": report["forward_seconds"],
        "backward_seconds": report["backward_seconds"],
        "optimizer_step_seconds": report["optimizer_step_seconds"],
        "optimizer_state_bytes": report["optimizer_state"]["total_state_tensor_bytes"],
        "peak_rss_bytes_after_optimizer_step": report["peak_rss_bytes_after_optimizer_step"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
