"""Full-size ANC-100M recurrent adjoint gradient parity probe.

This is a short random-initialization correctness probe, not pretraining or a
language-quality benchmark. It stores the serial reference gradients on CPU so
the two full-size model instances need not coexist.
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from agi_ai import anc_omega
from agi_ai.anc_omega import ANCOmegaModel

try:
    from scripts import train_agi_100m_linear_attention as trainer
except ModuleNotFoundError:
    import train_agi_100m_linear_attention as trainer

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/architecture-search/agi-100m-anc-omega-reference-v1.json"


def _objective(model: ANCOmegaModel, tokens: torch.Tensor, targets: torch.Tensor,
               weights: torch.Tensor):
    logits, state = model(tokens, return_state=True)
    per_token = F.cross_entropy(
        logits.reshape(-1, 256), targets.reshape(-1), reduction="none",
    ).reshape_as(weights)
    loss = (per_token * weights).mean()
    loss = loss + 0.013 * state.layers[0].square().mean()
    loss = loss + 0.007 * state.fast_memory[0].square().mean()
    loss = loss + 0.003 * state.slow_memory[0].square().mean()
    return logits, state, loss


def _state_tensors(state):
    return (*state.layers, *state.fast_memory, *state.slow_memory)


def run(seed: int = 20261220, sequence_length: int = 8) -> dict[str, Any]:
    if seed < 0 or sequence_length < 1:
        raise ValueError("seed must be nonnegative and sequence_length positive")
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    manifest, candidate = trainer.load_model_candidate(MANIFEST)
    serial = ANCOmegaModel(candidate, activation_checkpoint_chunk_size=None)
    parameter_count = serial.count_parameters()
    assert parameter_count == manifest["parameter_accounting"]["formula_trainable_parameters"]
    tokens = torch.randint(0, 256, (1, sequence_length))
    targets = torch.randint(0, 256, (1, sequence_length))
    weights = torch.linspace(0.25, 1.5, sequence_length, dtype=torch.float32)[None, :]

    with tempfile.TemporaryDirectory(prefix="anc100m-grad-") as directory:
        checkpoint = Path(directory) / "initial-state.pt"
        torch.save(serial.state_dict(), checkpoint)
        serial_logits, serial_state, serial_loss = _objective(serial, tokens, targets, weights)
        serial_loss.backward()
        reference_grads = {
            name: parameter.grad.detach().cpu().clone()
            for name, parameter in serial.named_parameters()
        }
        assert all(torch.isfinite(value).all() for value in reference_grads.values())
        reference_logits = serial_logits.detach().cpu().clone()
        reference_state = tuple(value.detach().cpu().clone() for value in _state_tensors(serial_state))
        reference_loss = float(serial_loss.detach())
        del serial, serial_logits, serial_state, serial_loss
        gc.collect()

        parallel = ANCOmegaModel(candidate, activation_checkpoint_chunk_size=None)
        parallel.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        rows = []
        for use_newton, serial_backward, backend in (
            (False, False, "serial_forward_tree_vjp"),
            (True, False, "newton_tree_vjp"),
            (False, True, "serial_forward_serial_vjp"),
            (True, True, "newton_serial_vjp"),
        ):
            parallel.zero_grad(set_to_none=True)
            parallel.use_tree_adjoint(
                True, newton=use_newton, serial_backward=serial_backward,
            )
            accepted: list[bool] = []
            if use_newton:
                original = anc_omega.newton_states

                def tracked(*args, _original=original, _accepted=accepted, **kwargs):
                    states, ok = _original(*args, **kwargs)
                    _accepted.append(bool(ok))
                    return states, ok

                anc_omega.newton_states = tracked
            try:
                logits, state, loss = _objective(parallel, tokens, targets, weights)
                loss.backward()
            finally:
                if use_newton:
                    anc_omega.newton_states = original

            torch.testing.assert_close(
                logits.detach().cpu(), reference_logits, rtol=5e-5, atol=2e-6,
            )
            actual_state = tuple(value.detach().cpu() for value in _state_tensors(state))
            max_state_error = max(
                float((a - b).abs().max()) for a, b in zip(actual_state, reference_state, strict=True)
            )
            assert max_state_error <= 2e-6
            assert abs(float(loss.detach()) - reference_loss) <= 2e-6

            sum_diff_sq = 0.0
            sum_ref_sq = 0.0
            max_abs_error = 0.0
            for name, parameter in parallel.named_parameters():
                actual = parameter.grad
                expected = reference_grads[name]
                assert actual is not None and torch.isfinite(actual).all()
                difference = actual.detach().cpu() - expected
                max_abs_error = max(max_abs_error, float(difference.abs().max()))
                sum_diff_sq += float(difference.square().sum())
                sum_ref_sq += float(expected.square().sum())
                torch.testing.assert_close(actual.detach().cpu(), expected, rtol=2e-3, atol=2e-5)

            relative_l2 = (sum_diff_sq / max(sum_ref_sq, 1e-30)) ** 0.5
            assert relative_l2 <= 2e-4
            if use_newton:
                assert len(accepted) == len(parallel.blocks) and all(accepted), (
                    "full-size Newton forward silently fell back to serial"
                )
            rows.append({
                "backend": backend,
                "newton_converged_layers": sum(accepted) if use_newton else None,
                "max_state_abs_error": max_state_error,
                "max_gradient_abs_error": max_abs_error,
                "global_gradient_relative_l2": relative_l2,
                "loss_abs_error": abs(float(loss.detach()) - reference_loss),
            })
            del logits, state, loss
            gc.collect()

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mib = (
        peak_rss / (1024 * 1024) if sys.platform == "darwin" else peak_rss / 1024
    )
    return {
        "schema_version": "anc-100m-full-model-gradient-parity-v2",
        "evidence_scope": "full_size_random_init_gradient_parity_not_pretraining",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": "cpu",
        "seed": seed,
        "batch_size": 1,
        "sequence_length": sequence_length,
        "trainable_parameters": parameter_count,
        "wall_seconds": time.perf_counter() - started,
        "process_peak_rss_mib": peak_rss_mib,
        "token_varying_cross_entropy_weights": True,
        "auxiliary_state_losses": ["recurrent", "fast_memory", "slow_memory"],
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--sequence-length", type=int, default=8)
    args = parser.parse_args()
    result = run(seed=args.seed, sequence_length=args.sequence_length)
    print(json.dumps(result, indent=2))
