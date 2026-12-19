"""Validated, reproducible token-threshold schedules for AGI-100M mixtures."""

# ruff: noqa: I001

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .mixture_sampler import CategoryMixtureSampler


SCHEDULE_SCHEMA = "agi100m-mixture-schedule-v1"
SCHEDULE_STATUS = "candidate_schedule_only_not_training_approval"


def _finite_nonnegative(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return number


def load_mixture_schedule(
    path: Path,
    sampler: CategoryMixtureSampler,
) -> tuple[list[dict[str, Any]], str]:
    """Load and validate a pinned offline schedule bound to one mixture manifest."""
    path = Path(path)
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("mixture schedule must be a JSON object")
    if payload.get("schema_version") != SCHEDULE_SCHEMA:
        raise ValueError(f"schedule schema_version must be {SCHEDULE_SCHEMA!r}")
    if payload.get("status") != SCHEDULE_STATUS:
        raise ValueError(f"schedule status must be {SCHEDULE_STATUS!r}")
    if payload.get("mixture_manifest_sha256") != sampler.manifest_sha256:
        raise ValueError("schedule mixture manifest SHA-256 does not match the loaded sampler")

    points = payload.get("switch_points")
    if not isinstance(points, list) or not points:
        raise ValueError("schedule requires a non-empty switch_points list")

    validated: list[dict[str, Any]] = []
    previous_threshold = -1
    expected_categories = set(sampler.category_names)
    for index, point in enumerate(points):
        field = f"switch_points[{index}]"
        if not isinstance(point, dict):
            raise TypeError(f"{field} must be an object")
        threshold = point.get("at_tokens")
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
            raise ValueError(f"{field}.at_tokens must be a non-negative integer")
        if threshold <= previous_threshold:
            raise ValueError("schedule token thresholds must be strictly increasing")
        if index == 0 and threshold != 0:
            raise ValueError("the first schedule switch point must start at token 0")
        previous_threshold = threshold

        weights = point.get("category_weights")
        if not isinstance(weights, dict):
            raise TypeError(f"{field}.category_weights must be an object")
        if set(weights) != expected_categories:
            raise ValueError(f"{field}.category_weights must contain exactly the sampler categories")
        parsed_weights = {
            name: _finite_nonnegative(weights[name], f"{field}.category_weights.{name}")
            for name in sampler.category_names
        }
        weight_sum = sum(parsed_weights.values())
        if weight_sum <= 0:
            raise ValueError(f"{field}.category_weights must sum to a positive value")
        normalized = {name: value / weight_sum for name, value in parsed_weights.items()}
        for name, floor in sampler.min_weights.items():
            if normalized[name] + 1e-9 < floor:
                raise ValueError(f"{field} weight for {name!r} is below its sampler floor")

        max_l1 = _finite_nonnegative(point.get("max_l1_change", 0.10), f"{field}.max_l1_change")
        if max_l1 <= 0 or max_l1 > 2:
            raise ValueError(f"{field}.max_l1_change must be in (0, 2]")

        validated.append({
            "at_tokens": threshold,
            "category_weights": parsed_weights,
            "max_l1_change": max_l1,
        })

    return validated, sha256


def apply_due_switches(
    schedule: list[dict[str, Any]],
    next_index: int,
    tokens_seen: int,
    sampler: CategoryMixtureSampler,
) -> tuple[int, list[dict[str, Any]]]:
    """Apply all schedule events due by tokens_seen; return the next event index."""
    if isinstance(next_index, bool) or not isinstance(next_index, int):
        raise TypeError("next_index must be an integer")
    if next_index < 0 or next_index > len(schedule):
        raise ValueError("next_index is outside the schedule")
    if isinstance(tokens_seen, bool) or not isinstance(tokens_seen, int) or tokens_seen < 0:
        raise ValueError("tokens_seen must be a non-negative integer")

    applied = []
    while next_index < len(schedule) and schedule[next_index]["at_tokens"] <= tokens_seen:
        event = schedule[next_index]
        weights = sampler.update_weights(
            event["category_weights"],
            max_l1_change=event["max_l1_change"],
        )
        applied.append({
            "at_tokens": event["at_tokens"],
            "tokens_seen": tokens_seen,
            "category_weights": weights,
            "schedule_index": next_index,
        })
        next_index += 1
    return next_index, applied
