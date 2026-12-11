"""Plan token-level corpus rebalancing from an acquisition audit JSON.

This utility performs arithmetic only. It does not relabel, approve, filter, or
rewrite any corpus records.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_report(audit: dict[str, Any]) -> dict[str, Any]:
    """Return a deterministic quota-gap report for an acquisition audit."""
    raw_categories = audit.get("categories")
    if not isinstance(raw_categories, dict) or not raw_categories:
        raise ValueError("audit must contain a non-empty categories object")

    categories: dict[str, dict[str, int]] = {}
    for name, raw in sorted(raw_categories.items()):
        if not isinstance(raw, dict):
            raise ValueError(f"category {name!r} must be an object")
        try:
            target = int(raw["target_tokens"])
            actual = int(raw["actual_tokens"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"category {name!r} requires integer target_tokens and actual_tokens"
            ) from exc
        if target <= 0 or actual < 0:
            raise ValueError(f"category {name!r} has invalid token counts")
        categories[name] = {"target": target, "actual": actual}

    target_total = int(audit.get(
        "target_training_tokens",
        sum(item["target"] for item in categories.values()),
    ))
    if target_total <= 0:
        raise ValueError("target_training_tokens must be positive")
    target_sum = sum(item["target"] for item in categories.values())
    current_total = sum(item["actual"] for item in categories.values())

    planned: dict[str, dict[str, Any]] = {}
    deficits = 0
    excesses = 0
    for name, item in categories.items():
        target = item["target"]
        actual = item["actual"]
        deficit = max(0, target - actual)
        excess = max(0, actual - target)
        deficits += deficit
        excesses += excess
        planned[name] = {
            "actual_tokens": actual,
            "target_tokens": target,
            "actual_share": round(actual / current_total, 8) if current_total else 0.0,
            "target_share": round(target / target_total, 8),
            "target_coverage": round(actual / target, 8),
            "additional_tokens_needed": deficit,
            "tokens_above_quota": excess,
            "provisional_keep_cap": min(actual, target),
        }

    declared_actual = audit.get("actual_tokens")
    declared_matches = (
        None if declared_actual is None else int(declared_actual) == current_total
    )
    return {
        "schema_version": "agi100m-mixture-rebalance-plan-v1",
        "status": "planning_only_not_training_approval",
        "target_training_tokens": target_total,
        "sum_of_category_targets": target_sum,
        "category_targets_match_total": target_sum == target_total,
        "current_category_token_total": current_total,
        "declared_audit_actual_tokens": declared_actual,
        "declared_actual_matches_category_sum": declared_matches,
        "overall_target_coverage": round(current_total / target_total, 8),
        "additional_tokens_needed_before_downsampling": deficits,
        "existing_tokens_above_category_quotas": excesses,
        "net_growth_to_target_total": max(0, target_total - current_total),
        "categories": planned,
        "limitations": [
            "Arithmetic only; does not validate semantic category labels.",
            "Does not verify source rights, privacy, quality, or benchmark contamination.",
            "Does not select documents or alter source artifacts.",
            "Provisional keep caps must not be applied before source and label audits.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    audit = json.loads(args.input.read_text(encoding="utf-8"))
    report = build_report(audit)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
