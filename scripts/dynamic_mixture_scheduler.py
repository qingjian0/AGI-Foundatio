"""Build a stage-aware dynamic sampling mix from token gaps and optional feedback."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

DEFAULT_MIN_RELATIVE_WEIGHT = 0.35
DEFAULT_MAX_RELATIVE_WEIGHT = 1.8
PHASES = {"warmup", "middle", "late"}


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return result


def _read_feedback(feedback: dict[str, Any] | None, category: str) -> dict[str, Any]:
    if feedback is None:
        return {}
    categories = feedback.get("categories", {})
    if not isinstance(categories, dict):
        raise TypeError("feedback categories must be an object")
    item = categories.get(category, {})
    if not isinstance(item, dict):
        raise TypeError(f"feedback for {category!r} must be an object")
    return item


def build_dynamic_mix(
    snapshot: dict[str, Any],
    feedback: dict[str, Any] | None = None,
    *,
    phase: str = "middle",
    progress: float = 0.5,
    min_relative_weight: float = DEFAULT_MIN_RELATIVE_WEIGHT,
    max_relative_weight: float = DEFAULT_MAX_RELATIVE_WEIGHT,
) -> dict[str, Any]:
    """Calculate normalized category weights; never grants source or training approval."""
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {sorted(PHASES)}")
    progress = _finite_number(progress, "progress")
    if progress > 1:
        raise ValueError("progress must be in [0, 1]")
    min_relative_weight = _finite_number(min_relative_weight, "min_relative_weight")
    max_relative_weight = _finite_number(max_relative_weight, "max_relative_weight")
    if min_relative_weight <= 0 or max_relative_weight < min_relative_weight:
        raise ValueError("relative weight bounds must be positive and ordered")

    categories = snapshot.get("categories")
    budget = snapshot.get("target_training_tokens")
    if not isinstance(categories, dict) or not categories:
        raise ValueError("snapshot requires non-empty categories")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("snapshot target_training_tokens must be a positive integer")

    base: dict[str, float] = {}
    actuals: dict[str, int] = {}
    for name, item in sorted(categories.items()):
        if not isinstance(item, dict):
            raise TypeError(f"category {name!r} must be an object")
        target = item.get("target_tokens")
        actual = item.get("actual_tokens")
        if isinstance(target, bool) or not isinstance(target, int) or target <= 0:
            raise ValueError(f"category {name!r} requires positive integer target_tokens")
        if isinstance(actual, bool) or not isinstance(actual, int) or actual < 0:
            raise ValueError(f"category {name!r} requires non-negative integer actual_tokens")
        base[name] = target / budget
        actuals[name] = actual
    if sum(item["target_tokens"] for item in categories.values()) != budget:
        raise ValueError("category target_tokens must sum to target_training_tokens")

    phase_strength = {
        "warmup": 0.1 + 0.3 * progress,
        "middle": 0.45 + 0.35 * progress,
        "late": 0.25 + 0.2 * progress,
    }[phase]
    loss_strength = {"warmup": 0.0, "middle": 0.1 + 0.1 * progress,
                     "late": 0.2 + 0.2 * progress}[phase]
    quality_strength = {"warmup": 0.0, "middle": 0.1 + 0.1 * progress,
                        "late": 0.25 + 0.2 * progress}[phase]
    raw_weights: dict[str, float] = {}
    diagnostics: dict[str, dict[str, Any]] = {}

    for name, item in sorted(categories.items()):
        target = item["target_tokens"]
        actual = actuals[name]
        deficit_ratio = max(0.0, (target - actual) / target)
        overfill_ratio = max(0.0, (actual - target) / target)
        urgency = 1.0 + phase_strength * math.sqrt(deficit_ratio)
        if overfill_ratio:
            urgency /= 1.0 + phase_strength * min(overfill_ratio, 3.0)

        signals = _read_feedback(feedback, name)
        quality_factor = 1.0
        quality_rate = signals.get("high_or_medium_quality_rate")
        if quality_rate is not None:
            quality_rate = _finite_number(quality_rate, f"{name}.high_or_medium_quality_rate")
            if quality_rate > 1:
                raise ValueError(f"{name}.high_or_medium_quality_rate must be <= 1")
            quality_factor = 0.5 + quality_rate

        loss_factor = 1.0
        loss_ratio = signals.get("validation_loss_ratio")
        if loss_ratio is not None:
            loss_ratio = _finite_number(loss_ratio, f"{name}.validation_loss_ratio")
            if loss_ratio == 0:
                raise ValueError(f"{name}.validation_loss_ratio must be > 0")
            loss_factor = min(1.25, max(0.8, loss_ratio))

        relative = (
            1.0
            + phase_strength * (urgency - 1.0)
        ) * (
            1.0 + quality_strength * (quality_factor - 1.0)
        ) * (
            1.0 + loss_strength * (loss_factor - 1.0)
        )
        relative = min(max_relative_weight, max(min_relative_weight, relative))
        raw_weights[name] = base[name] * relative
        diagnostics[name] = {
            "base_target_share": round(base[name], 8),
            "actual_tokens": actual,
            "target_tokens": target,
            "deficit_ratio": round(deficit_ratio, 8),
            "overfill_ratio": round(overfill_ratio, 8),
            "quality_factor": round(quality_factor, 8),
            "validation_loss_factor": round(loss_factor, 8),
            "relative_weight_multiplier": round(relative, 8),
        }

    total = sum(raw_weights.values())
    weights = {name: value / total for name, value in raw_weights.items()}
    return {
        "schema_version": "agi100m-dynamic-mixture-v1",
        "status": "dynamic_sampling_plan_only_not_training_approval",
        "phase": phase,
        "progress": progress,
        "snapshot_id": snapshot.get("snapshot_id"),
        "source_snapshot": snapshot.get("source_snapshot"),
        "target_training_tokens": budget,
        "input_snapshot_category_total": sum(actuals.values()),
        "input_snapshot_sha256": hashlib.sha256(
            json.dumps(snapshot, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "feedback_sha256": (
            hashlib.sha256(
                json.dumps(feedback, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            if feedback is not None else None
        ),
        "category_weights": {name: round(value, 10) for name, value in weights.items()},
        "category_percentages": {
            name: round(value * 100, 6) for name, value in weights.items()
        },
        "diagnostics": diagnostics,
        "policy": {
            "method": (
                "target-share baseline × phase-aware deficit urgency × optional quality "
                "and validation-loss feedback"
            ),
            "feedback_missing_means_neutral": True,
            "source_rights_gate": (
                "unchanged; document selector still requires verified source rights"
            ),
            "human_audit_gate": (
                "category labels and quality signals remain provisional until weighted audit"
            ),
            "training_approval": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=sorted(PHASES), default="middle")
    parser.add_argument("--progress", type=float, default=0.5)
    args = parser.parse_args()

    snapshot = json.loads(args.input.read_text(encoding="utf-8"))
    feedback = (
        json.loads(args.feedback.read_text(encoding="utf-8"))
        if args.feedback else None
    )
    result = build_dynamic_mix(
        snapshot, feedback, phase=args.phase, progress=args.progress
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "phase": result["phase"],
        "category_percentages": result["category_percentages"],
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
