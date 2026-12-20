"""Compare ANC training backends on small, real repository documents.

Run from a checkout with PyTorch installed:
    PYTHONPATH=src OMP_NUM_THREADS=1 python scripts/benchmark_anc_adjoint_training.py

This diagnostic trains fresh matched models on identical byte batches. It does
not run the formal corpus release or measure general language capability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from agi_ai.anc_omega import ANCOmegaConfig, anc_omega_parameter_count

try:
    from scripts.train_agi_100m_linear_attention import build_training_model, optimizer_for
except ModuleNotFoundError:
    from train_agi_100m_linear_attention import build_training_model, optimizer_for

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "README.md"
HELDOUT = ROOT / "docs/anc-certified-scan.md"
BACKENDS = ("autograd", "tree", "serial_adjoint")


def candidate(sequence_length: int) -> dict[str, Any]:
    config = ANCOmegaConfig(128, 16, 256, 2, sequence_length, 0.95, 1, 0)
    return {
        "family": "anc_omega",
        "parameter_target": anc_omega_parameter_count(config),
        "parameter_tolerance_pct": 0,
        "factors": {
            "hidden_width": config.hidden_width,
            "group_dim": config.group_dim,
            "feed_forward_width": config.feed_forward_width,
            "depth": config.layer_count,
            "context": config.context_length,
            "contraction_bound": config.contraction_bound,
            "recurrent_update": "grouped_tanh_exact",
            "position": "recurrent_order",
        },
    }


def batches(raw: bytes, sequence_length: int, batch_size: int, count: int, seed: int):
    data = torch.tensor(list(raw), dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(
        len(data) - sequence_length, (count, batch_size), generator=generator,
    )
    rows = data[starts[..., None] + torch.arange(sequence_length + 1)]
    return rows[..., :-1], rows[..., 1:]


@torch.no_grad()
def bits_per_byte(model, inputs, targets) -> float:
    model.eval()
    losses = []
    for x, y in zip(inputs, targets, strict=True):
        losses.append(float(F.cross_entropy(model(x).flatten(0, 1), y.flatten())))
    model.train()
    return statistics.mean(losses) / math.log(2)


def run_case(
    *, seed: int, length: int, steps: int, batch_size: int, chunk_size: int,
    train_bytes: bytes, heldout_bytes: bytes,
) -> dict[str, Any]:
    config = candidate(length)
    models, optimizers = {}, {}
    for name in BACKENDS:
        torch.manual_seed(seed)
        model = build_training_model(
            config, activation_checkpoint_chunk_size=chunk_size,
            tree_adjoint=name == "tree", serial_backward=name == "serial_adjoint",
        )
        models[name] = model
        optimizers[name] = optimizer_for(model, 1e-4, 0.1)

    train = batches(train_bytes, length, batch_size, steps, seed + 101)
    heldout = batches(heldout_bytes, length, batch_size, 4, 731)
    initial_bpb = {name: bits_per_byte(model, *heldout) for name, model in models.items()}
    times: dict[str, list[float]] = {name: [] for name in BACKENDS}
    losses: dict[str, list[float]] = {name: [] for name in BACKENDS}
    differences = {
        name: {"max_abs_logit": 0.0, "max_abs_gradient": 0.0, "max_abs_parameter": 0.0}
        for name in BACKENDS[1:]
    }

    for step, (x, y) in enumerate(zip(*train, strict=True)):
        # Rotate order each step to balance warm-cache and scheduler effects.
        shift = step % len(BACKENDS)
        order = BACKENDS[shift:] + BACKENDS[:shift]
        logits_by_backend = {}
        for name in order:
            model, opt = models[name], optimizers[name]
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            elapsed = time.perf_counter() - start
            if step > 0:  # Exclude allocation and initialization on first update.
                times[name].append(elapsed)
            losses[name].append(float(loss.detach()))
            logits_by_backend[name] = logits.detach()

        reference = models[BACKENDS[0]]
        for name, metrics in differences.items():
            output, expected = logits_by_backend[name], logits_by_backend[BACKENDS[0]]
            torch.testing.assert_close(output, expected, atol=2e-4, rtol=2e-4)
            metrics["max_abs_logit"] = max(metrics["max_abs_logit"], float((output - expected).abs().max()))
            for p, q in zip(models[name].parameters(), reference.parameters(), strict=True):
                # Check the actual clipped gradients consumed by the optimizer.
                torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-3)
                torch.testing.assert_close(p, q, atol=2e-5, rtol=2e-4)
                metrics["max_abs_gradient"] = max(
                    metrics["max_abs_gradient"], float((p.grad - q.grad).abs().max()),
                )
                metrics["max_abs_parameter"] = max(
                    metrics["max_abs_parameter"], float((p.detach() - q.detach()).abs().max()),
                )

    results = {}
    for name, model in models.items():
        seconds = times[name]
        median_seconds = statistics.median(seconds)
        results[name] = {
            "heldout_initial_bits_per_byte": initial_bpb[name],
            "heldout_final_bits_per_byte": bits_per_byte(model, *heldout),
            "training_loss_nats": losses[name],
            "timed_step_seconds": seconds,
            "median_step_seconds": median_seconds,
            "median_byte_tokens_per_second": batch_size * length / median_seconds,
            "aggregate_byte_tokens_per_second": batch_size * length * len(seconds) / sum(seconds),
            "median_speedup_vs_autograd": statistics.median(times[BACKENDS[0]]) / median_seconds,
            "gradient_and_parameter_parity": differences.get(name),
            "actual_model_backend": model.parameter_manifest()["solution"]["backend"],
        }
    return {
        "seed": seed, "sequence_length": length, "batch_size": batch_size,
        "optimizer_steps": steps, "tokens_per_backend": steps * batch_size * length,
        "activation_checkpoint_chunk_size": chunk_size,
        "trainable_parameters": config["parameter_target"],
        "configuration": config,
        "backends": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29])
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    train_bytes, heldout_bytes = TRAIN.read_bytes(), HELDOUT.read_bytes()
    if (
        args.steps < 2 or min(args.batch_size, args.chunk_size, args.threads) < 1
        or any(length < 1 or length >= min(len(train_bytes), len(heldout_bytes)) for length in args.lengths)
        or any(seed < 0 for seed in args.seeds)
    ):
        parser.error("invalid training, sequence length, or seed configuration")
    torch.set_num_threads(args.threads)
    cases = [
        run_case(
            seed=seed, length=length, steps=args.steps, batch_size=args.batch_size,
            chunk_size=args.chunk_size, train_bytes=train_bytes, heldout_bytes=heldout_bytes,
        )
        for seed in args.seeds for length in args.lengths
    ]
    report = {
        "schema_version": "anc-matched-adjoint-training-perf-v1",
        "evidence_scope": "small complete ANC model on repository prose; no formal corpus release",
        "environment": {
            "device": "cpu", "torch": torch.__version__, "python": platform.python_version(),
            "platform": platform.platform(), "threads": torch.get_num_threads(), "dtype": "float32",
        },
        "documents": [
            {
                "path": str(path.relative_to(ROOT)), "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            for path, raw in ((TRAIN, train_bytes), (HELDOUT, heldout_bytes))
        ],
        "optimizer": {"type": "AdamW", "learning_rate": 1e-4, "weight_decay": 0.1, "grad_norm_clip": 1.0},
        "heldout_batch_seed": 731,
        "cases": cases,
    }
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
