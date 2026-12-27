"""Measure serial vs Newton+affine-scan recurrence throughput for ANC-Omega.

This isolates one grouped-tanh recurrent layer from the 99.8M parameter model.
It is a forward-kernel benchmark, not a complete training benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/architecture-search/agi-100m-anc-omega-reference-v1.json"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import agi_ai.anc_omega as anc_omega_module
from agi_ai.anc_omega import (
    bounded_recurrent_weight,
    grouped_tanh_scan,
    load_anc_omega_config,
    newton_states,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _median_time(
    fn: Callable[[], Any], *, device: torch.device, warmup: int, repeats: int,
) -> tuple[float, Any, list[float]]:
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats positive")
    for _ in range(warmup):
        value = fn()
        _sync(device)
        del value
    timings: list[float] = []
    last: Any = None
    for _ in range(repeats):
        _sync(device)
        started = time.perf_counter()
        last = fn()
        _sync(device)
        timings.append(time.perf_counter() - started)
    return statistics.median(timings), last, timings


def _newton_with_iteration_count(
    x: Tensor, weight: Tensor, initial_state: Tensor, *, budget: int,
) -> tuple[tuple[Tensor, bool], int]:
    """Run production Newton while counting top-level affine-prefix updates.

    The temporary prefix wrapper is safe here because this benchmark is strictly
    sequential. Recursive calls are excluded from the counter.
    """
    original_prefix = anc_omega_module._prefix
    depth = 0
    updates = 0

    def tracked_prefix(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        nonlocal depth, updates
        if depth == 0:
            updates += 1
        depth += 1
        try:
            return original_prefix(a, b)
        finally:
            depth -= 1

    anc_omega_module._prefix = tracked_prefix
    try:
        output = newton_states(x, weight, initial_state, budget=budget)
    finally:
        anc_omega_module._prefix = original_prefix
    return output, updates


def _benchmark_budget(
    x: Tensor,
    weight: Tensor,
    initial_state: Tensor,
    *,
    budget: int,
    serial_state: Tensor,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    update_counts: list[int] = []
    acceptance_flags: list[bool] = []

    def run_once() -> tuple[Tensor, bool]:
        (state, accepted), updates = _newton_with_iteration_count(
            x, weight, initial_state, budget=budget,
        )
        update_counts.append(updates)
        acceptance_flags.append(bool(accepted))
        return state, accepted

    median, output, samples = _median_time(
        run_once, device=x.device, warmup=warmup, repeats=repeats,
    )
    state, accepted = output
    timed_updates = update_counts[-repeats:]
    timed_acceptances = acceptance_flags[-repeats:]
    accepted_all = len(timed_acceptances) == repeats and all(timed_acceptances)
    accepted_last = bool(timed_acceptances[-1]) if timed_acceptances else False
    state_error = (
        float((state - serial_state).abs().max()) if accepted_all else None
    )
    return {
        "budget": budget,
        "accepted_last_run": accepted_last,
        "accepted_all_timed_runs": accepted_all,
        "serial_fallback_observed": not accepted_all,
        "affine_prefix_updates_per_timed_run": timed_updates,
        "affine_prefix_updates_median": (
            float(statistics.median(timed_updates)) if timed_updates else None
        ),
        "median_seconds": median,
        "tokens_per_second": x.shape[1] / max(median, 1e-12),
        "samples_seconds": samples,
        "max_state_abs_error_when_accepted": state_error,
    }


def benchmark_pair(
    x: Tensor,
    weight: Tensor,
    initial_state: Tensor,
    *,
    budget: int = 5,
    warmup: int = 1,
    repeats: int = 3,
    budget_sweep: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Compare exact serial recurrence and sweep low-budget Newton convergence."""
    if x.ndim != 4 or weight.ndim != 3 or initial_state.ndim != 3:
        raise ValueError("expected x=[B,T,G,D], weight=[G,D,D], state=[B,G,D]")
    if x.shape[0] != initial_state.shape[0] or x.shape[2:] != initial_state.shape[1:]:
        raise ValueError("input and initial-state shapes do not match")
    if weight.shape != (x.shape[2], x.shape[3], x.shape[3]):
        raise ValueError("recurrent weight shape does not match grouped state")
    if budget < 1:
        raise ValueError("Newton budget must be positive")
    if any(value < 1 for value in budget_sweep):
        raise ValueError("all Newton sweep budgets must be positive")
    device = x.device

    serial_median, serial_state, serial_samples = _median_time(
        lambda: grouped_tanh_scan(x, weight, initial_state)[0],
        device=device, warmup=warmup, repeats=repeats,
    )
    newton_median, newton_output, newton_samples = _median_time(
        lambda: newton_states(x, weight, initial_state, budget=budget),
        device=device, warmup=warmup, repeats=repeats,
    )
    newton_state, accepted = newton_output
    max_abs_error = float((newton_state - serial_state).abs().max())
    torch.testing.assert_close(newton_state, serial_state, rtol=2e-5, atol=2e-5)
    tokens = x.shape[1]
    rho = float(weight.abs().sum(dim=-1).amax())
    sweep = [
        _benchmark_budget(
            x, weight, initial_state, budget=sweep_budget,
            serial_state=serial_state, warmup=warmup, repeats=repeats,
        )
        for sweep_budget in budget_sweep
    ]
    return {
        "sequence_length": tokens,
        "batch_size": x.shape[0],
        "groups": x.shape[2],
        "group_dim": x.shape[3],
        "contraction_bound_observed": rho,
        "newton_budget": budget,
        "newton_accepted_all_repeats": bool(accepted),
        "serial_median_seconds": serial_median,
        "newton_scan_median_seconds": newton_median,
        "speedup_serial_over_newton_scan": serial_median / max(newton_median, 1e-12),
        "serial_tokens_per_second": tokens / max(serial_median, 1e-12),
        "newton_scan_tokens_per_second": tokens / max(newton_median, 1e-12),
        "serial_samples_seconds": serial_samples,
        "newton_scan_samples_seconds": newton_samples,
        "max_state_abs_error": max_abs_error,
        "newton_budget_sweep": sweep,
        "speedup_scope": "single_grouped_tanh_recurrent_layer_forward_only",
    }


def run(
    *,
    seed: int = 20261220,
    sequence_lengths: tuple[int, ...] = (128, 512, 2048),
    device_name: str = "cpu",
    threads: int = 1,
    warmup: int = 1,
    repeats: int = 3,
    newton_budget: int = 5,
    newton_budgets: tuple[int, ...] = (1, 2, 3),
) -> dict[str, Any]:
    if seed < 0 or not sequence_lengths or any(length < 1 for length in sequence_lengths):
        raise ValueError("seed and sequence lengths must be nonnegative/positive")
    if threads < 1:
        raise ValueError("threads must be positive")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(device_name)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    architecture = manifest["architecture"]
    candidate = {
        "family": manifest["family"],
        "parameter_target": manifest["target_trainable_parameters"],
        "parameter_tolerance_pct": manifest["parameter_tolerance_pct"],
        "factors": {
            "recurrent_update": architecture["recurrent_update"],
            "position": architecture["position"],
            "hidden_width": architecture["hidden_width"],
            "group_dim": architecture["group_dim"],
            "feed_forward_width": architecture["feed_forward_width"],
            "depth": architecture["layer_count"],
            "context": architecture["context_length"],
            "contraction_bound": architecture["contraction_bound"],
        },
    }
    config = load_anc_omega_config(candidate)
    std = 0.5 / math.sqrt(config.group_dim)
    weights: list[Tensor] = []
    for _ in range(config.layer_count):
        raw = torch.empty(config.groups, config.group_dim, config.group_dim)
        nn.init.normal_(raw, std=std)
        weights.append(bounded_recurrent_weight(raw, config.contraction_bound).to(device))

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for length in sequence_lengths:
        for layer_index, weight in enumerate(weights):
            torch.manual_seed(seed + length * 100 + layer_index)
            x = (0.5 * torch.randn(
                1, length, config.groups, config.group_dim, dtype=torch.float32,
            )).to(device)
            state = torch.zeros(1, config.groups, config.group_dim, device=device)
            result = benchmark_pair(
                x, weight, state, budget=newton_budget, warmup=warmup, repeats=repeats,
                budget_sweep=newton_budgets,
            )
            result["layer_index"] = layer_index
            result["seed"] = seed
            if not result["newton_accepted_all_repeats"]:
                raise AssertionError(
                    f"Newton did not converge for T={length}, layer={layer_index}; serial fallback is not accepted"
                )
            rows.append(result)
            del x, state
            if device.type == "cuda":
                torch.cuda.empty_cache()

    peak_rss_raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss_bytes = peak_rss_raw if sys.platform == "darwin" else peak_rss_raw * 1024
    return {
        "schema_version": "anc-newton-forward-throughput-v1",
        "evidence_scope": "isolated_anc_grouped_recurrence_forward_benchmark_not_full_model_training",
        "architecture": "ANC-OMEGA-GROUPED-TANH-EXACT",
        "trainable_model_parameters_reference": manifest["target_trainable_parameters"],
        "group_dim": config.group_dim,
        "groups": config.groups,
        "layers_benchmarked": config.layer_count,
        "device": str(device),
        "threads": threads,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "seed": seed,
        "sequence_lengths": list(sequence_lengths),
        "warmup_runs": warmup,
        "timed_repeats": repeats,
        "newton_budget": newton_budget,
        "newton_budget_sweep": list(newton_budgets),
        "wall_seconds": time.perf_counter() - started,
        "process_peak_rss_bytes": peak_rss_bytes,
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "cuda_peak_reserved_bytes": (
            torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        ),
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--sequence-lengths", default="128,512,2048")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--newton-budget", type=int, default=5)
    parser.add_argument("--newton-budgets", default="1,2,3")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lengths = tuple(int(value) for value in args.sequence_lengths.split(",") if value)
    budgets = tuple(int(value) for value in args.newton_budgets.split(",") if value)
    report = run(
        seed=args.seed, sequence_lengths=lengths, device_name=args.device,
        threads=args.threads, warmup=args.warmup, repeats=args.repeats,
        newton_budget=args.newton_budget, newton_budgets=budgets,
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
