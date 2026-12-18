"""Run a real CPU forward/backward smoke for one matched 100M architecture family."""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from agi_ai.linear_attention_family import LinearAttentionFamilyModel
from agi_ai.rwkv_family import RWKVFamilyModel
from agi_ai.ssm_family import DiagonalSSMFamilyModel
from agi_ai.transformer_family import TransformerFamilyModel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = (
    ROOT / "experiments/architecture-search/agi-100m-matched-family-reference-v1.json"
)
FACTORIES = {
    "transformer": TransformerFamilyModel,
    "state_space": DiagonalSSMFamilyModel,
    "rwkv": RWKVFamilyModel,
    "linear_attention": LinearAttentionFamilyModel,
}


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def run_smoke(
    candidate_id: str,
    *,
    sequence_length: int,
    threads: int,
    plan_path: Path = DEFAULT_PLAN,
) -> dict[str, Any]:
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive")
    if threads < 1:
        raise ValueError("threads must be positive")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    specification = next(
        (
            row
            for row in plan["candidates"]
            if row["candidate_id"] == candidate_id
        ),
        None,
    )
    if specification is None:
        raise ValueError(f"unknown 100M candidate ID: {candidate_id}")

    family = specification["family"]
    candidate = {
        "candidate_id": candidate_id,
        "family": family,
        "parameter_target": int(specification["parameter_target"]),
        "parameter_tolerance_pct": float(
            specification["parameter_tolerance_pct"]
        ),
        "factors": specification["factors"],
    }
    context_length = int(
        plan["shared_training_contract"]["context_length"]
    )
    if sequence_length > context_length:
        raise ValueError(
            f"sequence_length {sequence_length} exceeds shared context {context_length}"
        )

    torch.set_num_threads(threads)
    torch.manual_seed(17)
    factory = FACTORIES[family]

    rss_before_model = _peak_rss_bytes()
    init_started = time.perf_counter()
    model = factory(candidate).to(device="cpu")
    initialization_seconds = time.perf_counter() - init_started

    actual_parameters = int(model.count_parameters())
    formula_parameters = int(model.solution.trainable_parameters_formula)
    expected_parameters = int(specification["expected"]["trainable_parameters"])
    if actual_parameters != formula_parameters or actual_parameters != expected_parameters:
        raise AssertionError(
            f"{candidate_id}: formula={formula_parameters:,}, "
            f"actual={actual_parameters:,}, expected={expected_parameters:,}"
        )

    tokens = (
        torch.arange(sequence_length, dtype=torch.long).unsqueeze(0) + 17
    ).remainder(256)
    started = time.perf_counter()
    logits = model(tokens)
    forward_seconds = time.perf_counter() - started
    if not isinstance(logits, torch.Tensor):
        raise TypeError("model must return a logits tensor")
    if tuple(logits.shape) != (1, sequence_length, 256):
        raise AssertionError(f"unexpected logits shape: {tuple(logits.shape)}")
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("model produced non-finite logits")

    targets = (tokens + 1).remainder(256)
    loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("model produced a non-finite loss")

    started = time.perf_counter()
    loss.backward()
    backward_seconds = time.perf_counter() - started

    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    missing_gradients = sum(parameter.grad is None for parameter in parameters)
    nonfinite_gradients = sum(
        parameter.grad is not None
        and not bool(torch.isfinite(parameter.grad).all())
        for parameter in parameters
    )
    if missing_gradients:
        raise AssertionError(
            f"{candidate_id}: {missing_gradients} trainable tensors have no gradient"
        )
    if nonfinite_gradients:
        raise FloatingPointError(
            f"{candidate_id}: {nonfinite_gradients} tensors have non-finite gradients"
        )

    return {
        "schema_version": "agi-100m-family-runtime-smoke-v1",
        "status": "passed",
        "candidate_id": candidate_id,
        "family": family,
        "device": "cpu",
        "torch_version": torch.__version__,
        "threads": threads,
        "batch_size": 1,
        "sequence_length": sequence_length,
        "trainable_parameters": actual_parameters,
        "formula_parameters": formula_parameters,
        "trainable_tensor_count": len(parameters),
        "finite_gradient_tensor_count": len(parameters) - missing_gradients,
        "finite_gradients": True,
        "logits_shape": list(logits.shape),
        "loss": float(loss.detach()),
        "model_initialization_seconds": initialization_seconds,
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "forward_tokens_per_second": sequence_length / max(forward_seconds, 1e-9),
        "backward_tokens_per_second": sequence_length / max(backward_seconds, 1e-9),
        "peak_rss_bytes_before_model": rss_before_model,
        "peak_rss_bytes_after_backward": _peak_rss_bytes(),
        "optimizer_step_included": False,
        "formal_training_runs": 0,
        "evidence_boundary": (
            "full-context CPU forward/backward profile; no optimizer step or training run"
            if sequence_length == context_length
            else "CPU forward/backward profile only; no optimizer step or training run"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = run_smoke(
        args.candidate_id,
        sequence_length=args.sequence_length,
        threads=args.threads,
        plan_path=args.plan,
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
        "peak_rss_bytes_after_backward": report["peak_rss_bytes_after_backward"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
