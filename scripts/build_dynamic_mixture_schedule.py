"""Build a bounded, deterministic training-mixture schedule from proxy validation losses.

This is a report-only planner. It never selects documents or authorizes a corpus release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _bounded_normalize(
    raw: dict[str, float], baseline: dict[str, float], lower: float, upper: float
) -> dict[str, float]:
    """Project positive raw weights onto baseline-relative bounds and sum exactly to one."""
    names = sorted(raw)
    lows = {name: baseline[name] * lower for name in names}
    highs = {name: baseline[name] * upper for name in names}
    result: dict[str, float] = {}
    free = set(names)
    remaining = 1.0

    while free:
        total_raw = sum(raw[name] for name in free)
        if total_raw <= 0 or not math.isfinite(total_raw):
            raise ValueError("raw mixture weights must have a positive finite sum")
        proposed = {name: remaining * raw[name] / total_raw for name in free}
        clipped = False
        for name in sorted(free):
            if proposed[name] < lows[name]:
                result[name] = lows[name]
                remaining -= lows[name]
                free.remove(name)
                clipped = True
                break
            if proposed[name] > highs[name]:
                result[name] = highs[name]
                remaining -= highs[name]
                free.remove(name)
                clipped = True
                break
        if not clipped:
            result.update(proposed)
            break

    drift = 1.0 - sum(result.values())
    if abs(drift) > 1e-12:
        for name in names:
            candidate = result[name] + drift
            if lows[name] - 1e-12 <= candidate <= highs[name] + 1e-12:
                result[name] = candidate
                break
        else:
            raise ValueError("bounded simplex projection did not converge")
    return {name: result[name] for name in names}


def build_dynamic_schedule(
    payload: dict[str, Any],
    *,
    lower_multiplier: float = 0.75,
    upper_multiplier: float = 1.25,
    temperature: float = 0.20,
    smoothing: float = 0.50,
) -> dict[str, Any]:
    """Create per-window bounded weights from per-domain proxy validation loss."""
    gates = payload.get("release_gates")
    required_gates = (
        "source_rights_verified",
        "privacy_review_complete",
        "human_quality_review_complete",
        "deduplication_complete",
        "benchmark_contamination_review_complete",
        "split_isolation_verified",
    )
    if not isinstance(gates, dict):
        raise TypeError("release_gates object is required")
    unresolved = [name for name in required_gates if gates.get(name) is not True]
    if unresolved:
        raise ValueError(f"unresolved release gates: {', '.join(unresolved)}")

    for identity_field in ("corpus_snapshot_id", "proxy_experiment_id"):
        identity = payload.get(identity_field)
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError(f"{identity_field} must be a non-empty immutable identifier")
    seed_count = payload.get("seed_count")
    if isinstance(seed_count, bool) or not isinstance(seed_count, int) or seed_count < 3:
        raise ValueError("seed_count must be an integer of at least 3")

    tokens_per_window = payload.get("tokens_per_window", 100_000_000)
    if (
        isinstance(tokens_per_window, bool)
        or not isinstance(tokens_per_window, int)
        or tokens_per_window <= 0
    ):
        raise ValueError("tokens_per_window must be a positive integer")

    raw_baseline = payload.get("baseline_shares")
    if not isinstance(raw_baseline, dict) or not raw_baseline:
        raise ValueError("baseline_shares must be a non-empty object")
    baseline = {
        str(name): _finite_number(value, f"baseline_shares.{name}")
        for name, value in raw_baseline.items()
    }
    if any(value <= 0 for value in baseline.values()):
        raise ValueError("every baseline share must be positive")
    if not math.isclose(sum(baseline.values()), 1.0, rel_tol=0, abs_tol=1e-8):
        raise ValueError("baseline_shares must sum to 1.0")

    lower = _finite_number(lower_multiplier, "lower_multiplier")
    upper = _finite_number(upper_multiplier, "upper_multiplier")
    temp = _finite_number(temperature, "temperature")
    smooth = _finite_number(smoothing, "smoothing")
    if not (0 < lower <= 1 <= upper):
        raise ValueError("multipliers must satisfy 0 < lower <= 1 <= upper")
    if temp < 0:
        raise ValueError("temperature must be non-negative")
    if not (0 <= smooth < 1):
        raise ValueError("smoothing must be in [0, 1)")

    windows = payload.get("windows")
    if not isinstance(windows, list) or not windows:
        raise ValueError("windows must be a non-empty list")
    categories = set(baseline)
    previous = dict(baseline)
    output_windows: list[dict[str, Any]] = []
    expected_seed_ids: set[str] | None = None

    for index, window in enumerate(windows):
        if not isinstance(window, dict):
            raise TypeError(f"windows[{index}] must be an object")
        seed_losses = window.get("validation_loss_by_seed")
        if not isinstance(seed_losses, dict) or len(seed_losses) != seed_count:
            raise ValueError(
                f"windows[{index}].validation_loss_by_seed must contain exactly "
                f"{seed_count} distinct seed entries"
            )
        seed_ids = set(seed_losses)
        if expected_seed_ids is None:
            expected_seed_ids = seed_ids
        elif seed_ids != expected_seed_ids:
            raise ValueError(
                f"windows[{index}].validation_loss_by_seed must use the same seed IDs "
                "across every proxy window"
            )
        numeric_seed_losses: dict[str, dict[str, float]] = {}
        for seed_id, losses in sorted(seed_losses.items()):
            if not isinstance(seed_id, str) or not seed_id.strip():
                raise ValueError("every validation seed must have a non-empty identifier")
            if not isinstance(losses, dict) or set(losses) != categories:
                raise ValueError(
                    f"windows[{index}].validation_loss_by_seed.{seed_id} must contain "
                    f"exactly: {sorted(categories)}"
                )
            numeric_seed_losses[seed_id] = {
                name: _finite_number(
                    losses[name],
                    f"windows[{index}].validation_loss_by_seed.{seed_id}.{name}",
                )
                for name in sorted(categories)
            }
            if any(value <= 0 for value in numeric_seed_losses[seed_id].values()):
                raise ValueError("validation losses must be strictly positive")

        # Geometric mean preserves the log-loss scale used by the weighting rule.
        numeric_losses = {
            name: math.exp(
                sum(math.log(seed[name]) for seed in numeric_seed_losses.values())
                / seed_count
            )
            for name in sorted(categories)
        }
        mean_log_loss = sum(math.log(value) for value in numeric_losses.values()) / len(categories)
        raw = {
            name: baseline[name]
            * math.exp(
                temp * max(
                    -1.0,
                    min(1.0, math.log(numeric_losses[name]) - mean_log_loss),
                )
            )
            for name in sorted(categories)
        }
        target = _bounded_normalize(raw, baseline, lower, upper)
        smoothed = {
            name: smooth * previous[name] + (1.0 - smooth) * target[name]
            for name in sorted(categories)
        }
        final = _bounded_normalize(smoothed, baseline, lower, upper)
        token_start = index * tokens_per_window
        token_quotas = {
            name: int(tokens_per_window * final[name]) for name in sorted(categories)
        }
        remainder = tokens_per_window - sum(token_quotas.values())
        order = sorted(
            categories,
            key=lambda name: (
                -(tokens_per_window * final[name] - token_quotas[name]),
                name,
            ),
        )
        for name in order[:remainder]:
            token_quotas[name] += 1

        output_windows.append({
            "window_index": index,
            "token_start": token_start,
            "token_end_exclusive": token_start + tokens_per_window,
            "validation_loss": numeric_losses,
            "validation_loss_by_seed": numeric_seed_losses,
            "sampling_shares": final,
            "token_quotas": token_quotas,
            "sum_sampling_shares": sum(final.values()),
            "sum_token_quotas": sum(token_quotas.values()),
        })
        previous = final

    manifest = {
        "schema_version": "agi100m-dynamic-mixture-schedule-v1",
        "status": "bounded_proxy_schedule_report_only",
        "corpus_snapshot_id": payload["corpus_snapshot_id"],
        "proxy_experiment_id": payload["proxy_experiment_id"],
        "seed_count": seed_count,
        "target_training_tokens": len(windows) * tokens_per_window,
        "tokens_per_window": tokens_per_window,
        "bounds": {"lower_multiplier": lower, "upper_multiplier": upper},
        "temperature": temp,
        "smoothing": smooth,
        "baseline_shares": dict(sorted(baseline.items())),
        "release_gates": {name: True for name in required_gates},
        "windows": output_windows,
        "limitations": [
            "Proxy validation loss is a sampling signal, not a causal proof of optimal mixture.",
            "This schedule does not select documents or validate source-level rights by itself.",
            "Use an identical static-mixture control and at least three seeds for target-run acceptance.",
            "The locked test set must not be used to tune this schedule.",
        ],
    }
    canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    manifest["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lower-multiplier", type=float, default=0.75)
    parser.add_argument("--upper-multiplier", type=float, default=1.25)
    parser.add_argument("--temperature", type=float, default=0.20)
    parser.add_argument("--smoothing", type=float, default=0.50)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    manifest = build_dynamic_schedule(
        payload,
        lower_multiplier=args.lower_multiplier,
        upper_multiplier=args.upper_multiplier,
        temperature=args.temperature,
        smoothing=args.smoothing,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": manifest["status"],
        "target_training_tokens": manifest["target_training_tokens"],
        "windows": len(manifest["windows"]),
        "manifest_sha256": manifest["manifest_sha256"],
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
