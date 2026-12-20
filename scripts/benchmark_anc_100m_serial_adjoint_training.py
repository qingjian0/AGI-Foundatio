"""Matched CPU training-step benchmark of the canonical ANC-100M model.

Run from the checkout with sufficient RAM for two full models and optimizers:
    PYTHONPATH=src OMP_NUM_THREADS=2 python scripts/benchmark_anc_100m_serial_adjoint_training.py

This short real-document diagnostic is not the formal corpus training run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

try:
    from scripts.train_agi_100m_linear_attention import (
        build_training_model,
        load_model_candidate,
        optimizer_for,
    )
except ModuleNotFoundError:
    from train_agi_100m_linear_attention import (
        build_training_model,
        load_model_candidate,
        optimizer_for,
    )

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/architecture-search/agi-100m-anc-omega-reference-v1.json"
DOCUMENT = ROOT / "README.md"
BACKENDS = ("autograd", "serial_adjoint")
LENGTH = 128
STEPS = 5
CHUNK = 64
SEED = 47
LR = 1e-6
WEIGHT_DECAY = 0.1


def max_checked_difference(left, right, *, atol: float, rtol: float) -> float:
    """Check every element in bounded slices to avoid dense comparison temporaries."""
    maximum = 0.0
    for actual, expected in zip(
        left.detach().flatten().split(1_000_000),
        right.detach().flatten().split(1_000_000),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        maximum = max(maximum, float((actual - expected).abs().max()))
    return maximum


def run(threads: int = 2) -> dict[str, Any]:
    torch.set_num_threads(threads)
    manifest, candidate = load_model_candidate(MANIFEST)
    text = DOCUMENT.read_bytes()
    payload = text[:STEPS * (LENGTH + 1)]
    assert len(payload) == STEPS * (LENGTH + 1)
    batches = torch.tensor(list(payload)).reshape(STEPS, LENGTH + 1)

    models, optimizers = {}, {}
    for name in BACKENDS:
        torch.manual_seed(SEED)
        model = build_training_model(
            candidate, activation_checkpoint_chunk_size=CHUNK,
            serial_backward=name == "serial_adjoint",
        )
        assert model.count_parameters() == manifest["parameter_accounting"]["formula_trainable_parameters"]
        models[name] = model
        optimizers[name] = optimizer_for(model, LR, WEIGHT_DECAY)

    # Verify initialization before training. Comparisons are outside timed regions.
    for left, right in zip(
        models[BACKENDS[0]].parameters(), models[BACKENDS[1]].parameters(), strict=True,
    ):
        assert torch.equal(left, right)

    rows = []
    for step, row in enumerate(batches):
        results, outputs = {}, {}
        order = BACKENDS if step % 2 == 0 else BACKENDS[::-1]
        for name in order:
            model, opt = models[name], optimizers[name]
            started = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            logits = model(row[None, :-1])
            loss = F.cross_entropy(logits[0], row[1:])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            elapsed = time.perf_counter() - started
            results[name] = {
                "seconds": elapsed,
                "byte_tokens_per_second": LENGTH / elapsed,
                "loss_nats": float(loss.detach()),
                "gradient_norm_before_clip": float(norm.detach()),
            }
            outputs[name] = logits.detach()
            del logits, loss, norm

        reference, actual = BACKENDS
        torch.testing.assert_close(
            outputs[actual], outputs[reference], atol=1e-3, rtol=1e-3,
        )
        gradient_error, parameter_error = 0.0, 0.0
        for left, right in zip(
            models[actual].parameters(), models[reference].parameters(), strict=True,
        ):
            gradient_error = max(
                gradient_error, max_checked_difference(left.grad, right.grad, atol=1e-5, rtol=1e-3),
            )
            parameter_error = max(
                parameter_error, max_checked_difference(left, right, atol=1e-5, rtol=1e-4),
            )
        rows.append({
            "optimizer_step": step + 1,
            "execution_order": list(order),
            "warmup": step == 0,
            "backends": results,
            "max_abs_logit_error": float((outputs[actual] - outputs[reference]).abs().max()),
            "max_abs_clipped_gradient_error": gradient_error,
            "max_abs_parameter_error": parameter_error,
            "abs_loss_difference_nats": abs(
                results[actual]["loss_nats"] - results[reference]["loss_nats"],
            ),
        })
        print(json.dumps(rows[-1], allow_nan=False), flush=True)

    summary = {}
    for name in BACKENDS:
        elapsed = [row["backends"][name]["seconds"] for row in rows if not row["warmup"]]
        median_seconds = statistics.median(elapsed)
        summary[name] = {
            "median_step_seconds": median_seconds,
            "median_byte_tokens_per_second": LENGTH / median_seconds,
            "aggregate_byte_tokens_per_second": len(elapsed) * LENGTH / sum(elapsed),
            "actual_model_backend": models[name].parameter_manifest()["solution"]["backend"],
        }

    return {
        "schema_version": "anc-100m-matched-serial-adjoint-training-perf-v1",
        "evidence_scope": "full-size ANC CPU paired optimizer steps on real repository text",
        "environment": {
            "device": "cpu", "torch": torch.__version__, "python": platform.python_version(),
            "platform": platform.platform(), "threads": torch.get_num_threads(), "dtype": "float32",
        },
        "source_manifest": {
            "path": str(MANIFEST.relative_to(ROOT)),
            "sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        },
        "source_document": {
            "path": str(DOCUMENT.relative_to(ROOT)), "bytes": len(text),
            "sha256": hashlib.sha256(text).hexdigest(),
            "training_prefix_bytes": len(payload),
            "training_prefix_sha256": hashlib.sha256(payload).hexdigest(),
        },
        "trainable_parameters": manifest["parameter_accounting"]["formula_trainable_parameters"],
        "batch_size": 1, "sequence_length": LENGTH, "optimizer_steps": STEPS,
        "tokens_per_backend": STEPS * LENGTH,
        "activation_checkpoint_chunk_size": CHUNK,
        "seed": SEED,
        "optimizer": {"type": "AdamW", "learning_rate": LR, "weight_decay": WEIGHT_DECAY, "grad_norm_clip": 1.0},
        "summary_excluding_first_update": summary,
        "serial_adjoint_speedup_vs_autograd": (
            summary["autograd"]["median_step_seconds"]
            / summary["serial_adjoint"]["median_step_seconds"]
        ),
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "memory_scope": "peak RSS of both co-resident models, optimizers and comparisons; not per-backend memory",
        "steps": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    report = run(args.threads)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
