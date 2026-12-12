"""Plan deterministic token quotas from an acquisition audit.

This utility performs arithmetic only. It does not approve, filter, or rewrite corpus data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def allocate_integer_quotas(weights: dict[str, float], total_tokens: int) -> dict[str, int]:
    """Allocate an integer budget with the largest-remainder method."""
    if not isinstance(total_tokens, int) or isinstance(total_tokens, bool) or total_tokens <= 0:
        raise ValueError("total_tokens must be a positive integer")
    if not weights:
        raise ValueError("weights must be a non-empty object")
    normalized: dict[str, float] = {}
    for name, raw in weights.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise TypeError(f"weight for {name!r} must be numeric")
        value = float(raw)
        if value < 0 or not __import__("math").isfinite(value):
            raise ValueError(f"weight for {name!r} must be finite and non-negative")
        normalized[name] = value
    weight_sum = sum(normalized.values())
    if weight_sum <= 0:
        raise ValueError("weights must sum to a positive value")
    exact = {name: total_tokens * value / weight_sum for name, value in normalized.items()}
    quotas = {name: int(value) for name, value in exact.items()}
    remainder = total_tokens - sum(quotas.values())
    order = sorted(normalized, key=lambda name: (-(exact[name] - quotas[name]), name))
    for name in order[:remainder]:
        quotas[name] += 1
    return dict(sorted(quotas.items()))


def _category_actual(raw: dict[str, Any], name: str) -> int:
    value = raw.get("actual_tokens", raw.get("actual_tokens_with_eos"))
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"category {name!r} requires integer actual_tokens or actual_tokens_with_eos")
    if value < 0:
        raise ValueError(f"category {name!r} has negative actual token count")
    return value


def build_report(audit: dict[str, Any], training_budget: int | None = None) -> dict[str, Any]:
    """Return deterministic quota gaps from either legacy or acquisition-audit fields."""
    raw_categories = audit.get("categories")
    if not isinstance(raw_categories, dict) or not raw_categories:
        raise ValueError("audit must contain a non-empty categories object")

    actuals: dict[str, int] = {}
    weights: dict[str, float] = {}
    explicit_targets: dict[str, int] = {}
    for name, raw in sorted(raw_categories.items()):
        if not isinstance(raw, dict):
            raise TypeError(f"category {name!r} must be an object")
        actuals[name] = _category_actual(raw, name)
        if "target_tokens" in raw:
            target = raw["target_tokens"]
            if isinstance(target, bool) or not isinstance(target, int) or target <= 0:
                raise ValueError(f"category {name!r} has invalid target_tokens")
            explicit_targets[name] = target
        weight = raw.get("target_weight", raw.get("target_share"))
        if weight is not None:
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise TypeError(f"category {name!r} has invalid target_weight")
            if float(weight) < 0:
                raise ValueError(f"category {name!r} has negative target_weight")
            weights[name] = float(weight)

    budget = training_budget if training_budget is not None else audit.get("target_training_tokens")
    if budget is not None:
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise ValueError("target_training_tokens must be a positive integer")
    if explicit_targets and len(explicit_targets) == len(actuals) and budget is None:
        targets = explicit_targets
        budget = sum(targets.values())
    elif budget is not None:
        if not weights:
            raise ValueError("target_weight is required for every category when a training budget is set")
        missing = set(actuals) - set(weights)
        if missing:
            raise ValueError(f"missing target_weight for categories: {sorted(missing)}")
        targets = allocate_integer_quotas(weights, budget)
    elif len(explicit_targets) == len(actuals):
        targets = explicit_targets
        budget = sum(targets.values())
    else:
        raise ValueError("provide target_training_tokens with target_weight, or target_tokens per category")

    current_total = sum(actuals.values())
    planned: dict[str, dict[str, Any]] = {}
    deficits = excesses = 0
    for name in sorted(actuals):
        actual, target = actuals[name], targets[name]
        deficit, excess = max(0, target - actual), max(0, actual - target)
        deficits += deficit
        excesses += excess
        planned[name] = {
            "actual_tokens": actual,
            "target_tokens": target,
            "actual_share": round(actual / current_total, 8) if current_total else 0.0,
            "target_share": round(target / budget, 8),
            "target_coverage": round(actual / target, 8),
            "additional_tokens_needed": deficit,
            "tokens_above_quota": excess,
            "provisional_keep_cap": min(actual, target),
        }

    declared_actual = audit.get("actual_tokens")
    declared_matches = None if declared_actual is None else int(declared_actual) == current_total
    return {
        "schema_version": "agi100m-mixture-rebalance-plan-v2",
        "status": "planning_only_not_training_approval",
        "target_training_tokens": budget,
        "sum_of_category_targets": sum(targets.values()),
        "category_targets_match_total": sum(targets.values()) == budget,
        "current_category_token_total": current_total,
        "declared_audit_actual_tokens": declared_actual,
        "declared_actual_matches_category_sum": declared_matches,
        "overall_target_coverage": round(current_total / budget, 8),
        "additional_tokens_needed_before_downsampling": deficits,
        "existing_tokens_above_category_quotas": excesses,
        "net_growth_to_target_total": max(0, budget - current_total),
        "categories": planned,
        "limitations": [
            "Arithmetic only; does not validate semantic category labels.",
            "Does not verify source rights, privacy, quality, or benchmark contamination.",
            "Does not select documents or alter source artifacts.",
            "Quota outputs are planning manifests, not training approval.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--training-budget", type=int)
    args = parser.parse_args()
    audit = json.loads(args.input.read_text(encoding="utf-8"))
    report = build_report(audit, args.training_budget)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
