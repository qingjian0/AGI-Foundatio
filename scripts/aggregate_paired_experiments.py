"""Aggregate paired-seed UAGI-025 reports with deterministic bootstrap intervals."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean, stdev
from typing import Any


def metric_value(report: dict[str, Any], dotted_path: str) -> float:
    value: Any = report
    for component in dotted_path.split("."):
        if not isinstance(value, dict) or component not in value:
            raise KeyError(f"metric path not found: {dotted_path}")
        value = value[component]
    if not isinstance(value, int | float):
        raise TypeError(f"metric is not numeric: {dotted_path}")
    return float(value)


def paired_bootstrap(
    differences: list[float],
    *,
    seed: int = 17,
    resamples: int = 10_000,
) -> dict[str, float | int]:
    if not differences:
        raise ValueError("at least one paired difference is required")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    rng = random.Random(seed)
    estimates = [
        mean(rng.choices(differences, k=len(differences)))
        for _ in range(resamples)
    ]
    estimates.sort()
    lower = estimates[int(0.025 * (resamples - 1))]
    upper = estimates[int(0.975 * (resamples - 1))]
    return {
        "paired_seeds": len(differences),
        "mean_difference": mean(differences),
        "sample_std_difference": stdev(differences) if len(differences) > 1 else 0.0,
        "ci95_lower": lower,
        "ci95_upper": upper,
        "bootstrap_probability_positive": sum(value > 0 for value in estimates) / resamples,
        "bootstrap_resamples": resamples,
    }


def aggregate_reports(
    reports: list[dict[str, Any]],
    *,
    reference_model: str,
    metric: str,
    seed: int = 17,
    resamples: int = 10_000,
) -> dict[str, Any]:
    indexed: dict[tuple[str, str, int], dict[str, Any]] = {}
    for report in reports:
        key = (str(report["model"]), str(report.get("objective", "unknown")), int(report["seed"]))
        if key in indexed:
            raise ValueError(f"duplicate model/objective/seed report: {key}")
        indexed[key] = report

    objectives = sorted({key[1] for key in indexed})
    comparisons: dict[str, Any] = {}
    for objective in objectives:
        reference = {
            key[2]: metric_value(report, metric)
            for key, report in indexed.items()
            if key[0] == reference_model and key[1] == objective
        }
        if not reference:
            continue
        model_results = {}
        model_names = sorted({
            key[0] for key in indexed if key[1] == objective and key[0] != reference_model
        })
        for model in model_names:
            candidate = {
                key[2]: metric_value(report, metric)
                for key, report in indexed.items()
                if key[0] == model and key[1] == objective
            }
            paired_seeds = sorted(set(reference) & set(candidate))
            differences = [candidate[item] - reference[item] for item in paired_seeds]
            if not differences:
                continue
            result = paired_bootstrap(
                differences,
                seed=seed,
                resamples=resamples,
            )
            result["reference_model"] = reference_model
            result["candidate_model"] = model
            result["metric"] = metric
            result["objective"] = objective
            result["paired_seed_values"] = [
                {"seed": item, "difference": candidate[item] - reference[item]}
                for item in paired_seeds
            ]
            model_results[model] = result
        comparisons[objective] = model_results

    return {
        "method": "paired bootstrap percentile interval over seed-level metric differences",
        "reference_model": reference_model,
        "metric": metric,
        "seed": seed,
        "comparisons": comparisons,
        "interpretation": (
            "Positive differences favor candidate_model. Intervals quantify "
            "seed-to-seed uncertainty for this benchmark and metric only."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--reference-model", default="candidate_a")
    parser.add_argument(
        "--metric",
        default="splits.ood.constrained_ranking.exact_match",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--output", type=Path, default=Path("paired-comparison.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    result = aggregate_reports(
        reports,
        reference_model=args.reference_model,
        metric=args.metric,
        seed=args.seed,
        resamples=args.resamples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
