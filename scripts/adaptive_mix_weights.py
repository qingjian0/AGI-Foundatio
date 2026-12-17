"""Propose a phase-wise corpus-mixture update from per-domain held-out losses.

This emits a proposal only. It never edits the pinned v1 mixture or starts a
live sampler. Losses are normalized within each category against its own
baseline; category-level comparisons are not made from raw absolute losses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from scripts.validate_corpus_plan import MIXTURE, load_json
except ModuleNotFoundError:
    from validate_corpus_plan import MIXTURE, load_json


def propose_mix(
    mixture: dict[str, Any],
    baseline_losses: dict[str, float],
    current_losses: dict[str, float],
) -> dict[str, Any]:
    categories = mixture["categories"]
    alpha = float(mixture["adaptive_mix"]["share_update_smoothing"])
    max_delta = float(mixture["adaptive_mix"]["max_abs_share_delta_pct_points_per_phase"])
    min_multiplier = float(mixture["adaptive_mix"]["relative_multiplier_min"])
    max_multiplier = float(mixture["adaptive_mix"]["relative_multiplier_max"])
    old_shares = {row["category"]: float(row["share_pct"]) for row in categories}
    raw: dict[str, float] = {}
    for category, share in old_shares.items():
        base = float(baseline_losses[category])
        current = float(current_losses[category])
        if base <= 0 or current <= 0:
            raise ValueError(f"losses must be positive for {category}")
        multiplier = min(max_multiplier, max(min_multiplier, current / base))
        raw[category] = share * multiplier
    normalizer = sum(raw.values())
    desired = {key: value * 100.0 / normalizer for key, value in raw.items()}

    lower = {key: max(0.0, value - max_delta) for key, value in old_shares.items()}
    upper = {key: min(100.0, value + max_delta) for key, value in old_shares.items()}
    proposed = {
        key: min(upper[key], max(lower[key], value + alpha * (desired[key] - value)))
        for key, value in old_shares.items()
    }
    # Project the smoothed shares onto the 100% simplex while preserving the
    # per-category bounds. Equal residual redistribution is deterministic.
    for _ in range(200):
        residual = 100.0 - sum(proposed.values())
        if abs(residual) < 1e-10:
            break
        if residual > 0:
            eligible = [key for key in proposed if proposed[key] < upper[key] - 1e-12]
        else:
            eligible = [key for key in proposed if proposed[key] > lower[key] + 1e-12]
        if not eligible:
            raise RuntimeError("adaptive share bounds cannot be normalized to 100%")
        increment = residual / len(eligible)
        for key in eligible:
            proposed[key] = min(upper[key], max(lower[key], proposed[key] + increment))
    if abs(sum(proposed.values()) - 100.0) > 1e-8:
        raise RuntimeError("adaptive mixture projection failed to sum to 100%")

    rows = []
    for category in categories:
        name = category["category"]
        rows.append({
            "category": name,
            "old_share_pct": old_shares[name],
            "proposed_share_pct": proposed[name],
            "share_delta_pct_points": proposed[name] - old_shares[name],
            "baseline_loss": float(baseline_losses[name]),
            "current_loss": float(current_losses[name]),
            "loss_ratio": float(current_losses[name]) / float(baseline_losses[name]),
        })
    return {
        "proposal_version": "agi-corpus-adaptive-mix-proposal-v1",
        "source_mixture_version": mixture["schema_version"],
        "algorithm": mixture["adaptive_mix"]["algorithm"],
        "smoothing": alpha,
        "max_delta_before_renormalization_pct_points": max_delta,
        "categories": rows,
        "share_sum_pct": sum(row["proposed_share_pct"] for row in rows),
        "status": "proposal_only_requires_review",
        "training_budget_changed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-losses", type=Path, required=True)
    parser.add_argument("--current-losses", type=Path, required=True)
    parser.add_argument("--mixture", type=Path, default=MIXTURE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    mixture = load_json(args.mixture)
    baseline = load_json(args.baseline_losses)
    current = load_json(args.current_losses)
    proposal = propose_mix(mixture, baseline, current)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(proposal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": proposal["status"],
        "share_sum_pct": proposal["share_sum_pct"],
        "output": str(args.output),
        "training_budget_changed": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
