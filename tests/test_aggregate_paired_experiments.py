from __future__ import annotations

import pytest

from scripts.aggregate_paired_experiments import aggregate_reports, paired_bootstrap


def _report(model: str, seed: int, score: float) -> dict[str, object]:
    return {
        "model": model,
        "objective": "B2",
        "seed": seed,
        "splits": {"ood": {"constrained_ranking": {"exact_match": score}}},
    }


def test_paired_bootstrap_is_deterministic_and_reports_interval() -> None:
    first = paired_bootstrap([0.1, 0.2, 0.3], seed=8, resamples=500)
    second = paired_bootstrap([0.1, 0.2, 0.3], seed=8, resamples=500)
    assert first == second
    assert first["paired_seeds"] == 3
    assert first["ci95_lower"] <= first["mean_difference"] <= first["ci95_upper"]


def test_aggregation_pairs_by_seed_and_objective() -> None:
    reports = [
        _report("candidate_a", 1, 0.2),
        _report("candidate_a", 2, 0.4),
        _report("dense_m", 1, 0.3),
        _report("dense_m", 2, 0.5),
        _report("dense_m", 3, 0.9),
    ]
    result = aggregate_reports(
        reports,
        reference_model="candidate_a",
        metric="splits.ood.constrained_ranking.exact_match",
        resamples=500,
    )
    comparison = result["comparisons"]["B2"]["dense_m"]
    assert comparison["paired_seeds"] == 2
    assert comparison["mean_difference"] == pytest.approx(0.1)
    assert [item["seed"] for item in comparison["paired_seed_values"]] == [1, 2]


def test_duplicate_model_objective_seed_is_rejected() -> None:
    reports = [_report("candidate_a", 1, 0.2), _report("candidate_a", 1, 0.3)]
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_reports(reports, reference_model="candidate_a", metric="seed")


def test_empty_paired_differences_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one"):
        paired_bootstrap([])
