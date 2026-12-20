"""Dependency-free validation of replay-critical checkpoint runtime metadata."""
from __future__ import annotations

import math
from typing import Any


def validate_resume_runtime(
    checkpoint: dict[str, Any], expected: dict[str, Any], precision: str
) -> None:
    """Fail before state restoration when a reproducible continuation is unproven.

    This is a necessary compatibility check, not a bitwise-replay guarantee across
    compatible hardware or nondeterministic GPU kernels.
    """
    if checkpoint.get("runtime_contract") != expected:
        raise ValueError("checkpoint runtime contract is missing or differs from current execution")
    if "cuda_rng_state" not in checkpoint:
        raise ValueError("checkpoint missing CUDA RNG state field")
    rng_states = checkpoint["cuda_rng_state"]
    if expected["device_type"] == "cuda":
        if not isinstance(rng_states, (tuple, list)) or len(rng_states) != expected["cuda_count"]:
            raise ValueError("checkpoint CUDA RNG state count differs from current execution")
        if any(state is None for state in rng_states):
            raise ValueError("checkpoint missing CUDA RNG state")
    elif rng_states is not None:
        raise ValueError("cannot restore a CUDA checkpoint as CPU replay")
    scaler = checkpoint.get("scaler_state_dict")
    if not isinstance(scaler, dict) or (precision == "float16" and not scaler):
        raise ValueError("checkpoint missing required gradient scaler state")

    elapsed = checkpoint.get("elapsed_seconds")
    if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or not math.isfinite(elapsed)
        or elapsed < 0
    ):
        raise ValueError("checkpoint elapsed_seconds must be finite and nonnegative")
