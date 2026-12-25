"""Analyze prompt-conditioned output diversity in a completed UAGI-020 report.

This is a post-hoc diagnostic: it does not retrain models or infer capability.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

SCORE_RANGE_TOLERANCE = 1e-3


def _analyze_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("forced_choice_score_details must be non-empty")
    labels = sorted(rows[0]["label_nll"])
    if any(set(row["label_nll"]) != set(labels) for row in rows):
        raise ValueError("all score rows must contain the same labels")
    ranges = {
        label: max(float(row["label_nll"][label]) for row in rows)
        - min(float(row["label_nll"][label]) for row in rows)
        for label in labels
    }
    winners = [str(row["best_label"]) for row in rows]
    counts = Counter(winners)
    mean_score = sum(
        abs(float(row["label_nll"][label])) for row in rows for label in labels
    ) / (len(rows) * len(labels))
    max_range = max(ranges.values())
    agreement = max(counts.values()) / len(winners)
    return {
        "examples": len(rows),
        "labels": labels,
        "score_range_by_label": ranges,
        "max_score_range": max_range,
        "mean_absolute_score": mean_score,
        "relative_max_score_range": max_range / max(mean_score, 1e-12),
        "winner_counts": dict(sorted(counts.items())),
        "winner_agreement": agreement,
        "prompt_conditioning_collapsed": (
            max_range <= SCORE_RANGE_TOLERANCE and agreement == 1.0
        ),
        "interpretation": (
            "near_prompt_invariant_scores"
            if max_range <= SCORE_RANGE_TOLERANCE and agreement == 1.0
            else "measurable_prompt_conditioning"
        ),
    }


def analyze_report(report: dict[str, Any]) -> dict[str, Any]:
    if report.get("protocol") != "UAGI-020-small-sample-fit-transfer-gate":
        raise ValueError("input is not a UAGI-020 report")
    candidates: dict[str, Any] = {}
    for candidate, result in report["results"].items():
        seed_rows = []
        for seed_result in result["per_seed"]:
            for split in ("train", "ood"):
                seed_rows.append({
                    "seed": seed_result["seed"],
                    "split": split,
                    **_analyze_rows(
                        seed_result[split]["forced_choice_score_details"]
                    ),
                })
        candidates[candidate] = {
            "variant": result["variant"],
            "seed_split_results": seed_rows,
            "collapsed_seed_split_count": sum(
                item["prompt_conditioning_collapsed"] for item in seed_rows
            ),
            "seed_split_count": len(seed_rows),
            "all_seed_splits_collapsed": bool(seed_rows) and all(
                item["prompt_conditioning_collapsed"] for item in seed_rows
            ),
        }
    return {
        "protocol": "UAGI-021-prompt-conditioning-collapse-diagnostic",
        "source_protocol": report["protocol"],
        "score_range_tolerance": SCORE_RANGE_TOLERANCE,
        "candidates": candidates,
        "guardrail": (
            "Near-identical candidate-label scores across prompts indicate weak "
            "prompt conditioning in this evaluation. This diagnostic does not "
            "identify the causal mechanism and does not establish AGI capability."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("experiments/uagi-021/report.json"))
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    result = analyze_report(source)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
