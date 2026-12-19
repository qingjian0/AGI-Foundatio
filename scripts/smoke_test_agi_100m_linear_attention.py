"""Run a real CPU forward/backward smoke test for the 100M reference model."""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import torch

from agi_ai.linear_attention_family import LinearAttentionFamilyModel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = (
    ROOT
    / "experiments/architecture-search/agi-100m-linear-attention-reference-v1.json"
)
DEFAULT_REPORT = ROOT / "reports/agi-100m-linear-attention-runtime-v1.json"


def _peak_rss_bytes() -> int:
    """Return process peak resident set size in bytes on Linux/macOS."""
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _candidate_from_manifest(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    architecture = manifest["architecture"]
    candidate = {
        "family": manifest["family"],
        "parameter_target": manifest["target_trainable_parameters"],
        "parameter_tolerance_pct": manifest["parameter_tolerance_pct"],
        "factors": {
            "kernel_map": architecture["kernel_map"],
            "feature_dim": architecture["feature_dim"],
            "recurrent_update": architecture["recurrent_update"],
            "position": architecture["position"],
            "depth": architecture["layer_count"],
            "context": architecture["context_length"],
        },
    }
    return manifest, candidate


def run_smoke(
    manifest_path: Path,
    *,
    sequence_length: int,
    threads: int,
    optimizer_step: bool = False,
) -> dict[str, Any]:
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive")
    if threads < 1:
        raise ValueError("threads must be positive")

    torch.set_num_threads(threads)
    manifest, candidate = _candidate_from_manifest(manifest_path)
    context_limit = int(manifest["architecture"]["context_length"])
    if sequence_length > context_limit:
        raise ValueError(
            f"sequence_length {sequence_length} exceeds model context {context_limit}"
        )
    target = int(manifest["target_trainable_parameters"])
    expected = int(manifest["parameter_accounting"]["formula_trainable_parameters"])

    started = time.perf_counter()
    rss_before_model = _peak_rss_bytes()
    model = LinearAttentionFamilyModel(candidate).to(device="cpu")
    model_init_seconds = time.perf_counter() - started
    actual = model.count_parameters()
    if actual != expected:
        raise AssertionError(
            f"parameter count mismatch: instantiated={actual:,}, formula={expected:,}"
        )
    if abs(actual - target) * 100 > target * float(manifest["parameter_tolerance_pct"]):
        raise AssertionError("instantiated parameter count exceeds declared tolerance")

    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    if parameter_bytes != actual * 4:
        raise AssertionError("expected FP32 parameters for the CPU reference smoke")

    tokens = (
        torch.arange(sequence_length, dtype=torch.long).unsqueeze(0).remainder(256)
        + 11
    ).remainder(256)
    started = time.perf_counter()
    logits, state = model(tokens, return_state=True)
    forward_seconds = time.perf_counter() - started

    expected_shape = (1, sequence_length, 256)
    if tuple(logits.shape) != expected_shape:
        raise AssertionError(f"unexpected logits shape: {tuple(logits.shape)}")
    if not bool(torch.isfinite(logits).all()):
        raise AssertionError("forward pass produced non-finite logits")
    if not all(
        bool(torch.isfinite(layer.accumulator).all())
        and bool(torch.isfinite(layer.normalizer).all())
        for layer in state.layers
    ):
        raise AssertionError("forward pass produced non-finite recurrent state")

    loss = logits.float().square().mean()
    started = time.perf_counter()
    loss.backward()
    backward_seconds = time.perf_counter() - started

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    missing_gradients = sum(parameter.grad is None for parameter in parameters)
    nonfinite_gradients = sum(
        parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
        for parameter in parameters
    )
    if missing_gradients:
        raise AssertionError(f"{missing_gradients} trainable tensors have no gradient")
    if nonfinite_gradients:
        raise AssertionError(f"{nonfinite_gradients} trainable tensors have non-finite gradients")

    gradient_elements = sum(
        parameter.grad.numel()
        for parameter in parameters
        if parameter.grad is not None
    )
    gradient_bytes = sum(
        parameter.grad.numel() * parameter.grad.element_size()
        for parameter in parameters
        if parameter.grad is not None
    )
    if gradient_elements != actual:
        raise AssertionError(
            f"gradient element mismatch: {gradient_elements:,} != {actual:,}"
        )

    optimizer_step_seconds = None
    adamw_moment_bytes = 0
    optimizer_state_metadata_bytes = 0
    parameter_changed_after_optimizer_step = None
    finite_parameters_after_optimizer_step = None
    if optimizer_step:
        before = parameters[0].detach().clone()
        optimizer = torch.optim.AdamW(
            parameters,
            lr=1e-4,
            weight_decay=0.01,
            foreach=False,
        )
        optimizer_started = time.perf_counter()
        optimizer.step()
        optimizer_step_seconds = time.perf_counter() - optimizer_started
        parameter_changed_after_optimizer_step = not torch.equal(before, parameters[0])
        finite_parameters_after_optimizer_step = all(
            bool(torch.isfinite(parameter).all()) for parameter in parameters
        )
        if not parameter_changed_after_optimizer_step:
            raise AssertionError("AdamW optimizer step did not update the first trainable tensor")
        if not finite_parameters_after_optimizer_step:
            raise AssertionError("AdamW optimizer step produced non-finite parameters")
        adamw_moment_bytes = sum(
            tensor.numel() * tensor.element_size()
            for state in optimizer.state.values()
            for key, tensor in state.items()
            if key in {"exp_avg", "exp_avg_sq"} and torch.is_tensor(tensor)
        )
        optimizer_state_metadata_bytes = sum(
            tensor.numel() * tensor.element_size()
            for state in optimizer.state.values()
            for key, tensor in state.items()
            if key not in {"exp_avg", "exp_avg_sq"} and torch.is_tensor(tensor)
        )
        if adamw_moment_bytes != actual * 8:
            raise AssertionError(
                f"AdamW moment bytes mismatch: {adamw_moment_bytes:,} != {actual * 8:,}"
            )

    manifest_result = model.parameter_manifest()
    result = {
        "schema_version": "agi-100m-linear-attention-runtime-v1",
        "status": "passed",
        "device": "cpu",
        "torch_version": torch.__version__,
        "threads": threads,
        "source_candidate": manifest["source_candidate"],
        "target_trainable_parameters": target,
        "formula_trainable_parameters": expected,
        "instantiated_trainable_parameters": actual,
        "relative_error_pct": manifest_result["parameter_error_pct"],
        "dimensions": manifest_result["solution"],
        "input_shape": list(tokens.shape),
        "logits_shape": list(logits.shape),
        "finite_logits": True,
        "finite_recurrent_state": True,
        "trainable_tensor_count": len(parameters),
        "gradient_tensor_count": len(parameters) - missing_gradients,
        "gradient_elements": gradient_elements,
        "finite_gradients": True,
        "parameter_bytes_fp32": parameter_bytes,
        "gradient_bytes_fp32": gradient_bytes,
        "recurrent_state_elements_per_sequence": (
            manifest_result["runtime_state_elements_per_sequence"]
        ),
        "activation_checkpoint": manifest_result["activation_checkpoint"],
        "adamw_optimizer_step_validated": optimizer_step,
        "adamw_moment_bytes": adamw_moment_bytes,
        "optimizer_state_metadata_bytes": optimizer_state_metadata_bytes,
        "optimizer_step_seconds": optimizer_step_seconds,
        "parameter_changed_after_optimizer_step": parameter_changed_after_optimizer_step,
        "finite_parameters_after_optimizer_step": finite_parameters_after_optimizer_step,
        "peak_rss_bytes_after_optimizer_step": (
            _peak_rss_bytes() if optimizer_step else None
        ),
        "recurrent_state_bytes_per_sequence_fp32": (
            manifest_result["runtime_state_bytes_per_sequence_float32"]
        ),
        "loss": float(loss.detach()),
        "forward_tokens_per_second": sequence_length / max(forward_seconds, 1e-9),
        "backward_tokens_per_second": sequence_length / max(backward_seconds, 1e-9),
        "model_initialization_seconds": model_init_seconds,
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "peak_rss_bytes_before_model": rss_before_model,
        "peak_rss_bytes_after_backward": _peak_rss_bytes(),
        "optimizer_steps": 1 if optimizer_step else 0,
        "formal_training_runs": 0,
        "training_runs": 0,
        "evidence_boundary": (
            "one real CPU forward/backward and optional single AdamW step; "
            "not a formal training run"
        ),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--sequence-length", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--optimizer-step",
        action="store_true",
        help="allocate AdamW moments and execute one real optimizer update",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    report = run_smoke(
        args.manifest,
        sequence_length=args.sequence_length,
        threads=args.threads,
        optimizer_step=args.optimizer_step,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
