from __future__ import annotations

import pytest

from agi_ai.active_exploration import (
    CUSUM,
    PageHinkley,
    generate_counterexamples,
    score_experiments,
)


def test_cusum_detects_both_shift_directions() -> None:
    upward = CUSUM(0.2, 0.05, 1.0)
    for value in [0.2] * 20:
        result = upward.update(value)
    assert result["alarm"] is False
    for value in [0.9] * 5:
        result = upward.update(value)
    assert result["direction"] == "increase"

    downward = CUSUM(0.8, 0.05, 1.0)
    for value in [0.1] * 5:
        result = downward.update(value)
    assert result["direction"] == "decrease"


def test_cusum_reset_and_rejects_non_finite_values() -> None:
    detector = CUSUM(0.5, 0.0, 0.1)
    detector.update(1.0)
    detector.reset()
    assert detector.observations == 0
    assert detector.positive_sum == 0.0
    with pytest.raises(ValueError, match="finite"):
        detector.update(float("nan"))


def test_page_hinkley_detects_shift_and_resets() -> None:
    detector = PageHinkley(0.01, 0.5)
    for value in [0.2] * 30:
        result = detector.update(value)
    assert result["alarm"] is False
    for value in [0.95] * 12:
        result = detector.update(value)
    assert result["direction"] == "increase"
    detector.reset()
    assert detector.observations == 0


def test_information_gain_prefers_discriminating_experiment() -> None:
    prior = {"execution": 0.5, "environment": 0.5}
    experiments = {
        "uninformative": {
            "success": {"execution": 0.6, "environment": 0.6},
            "failure": {"execution": 0.4, "environment": 0.4},
        },
        "diagnostic": {
            "sensor_on": {"execution": 0.9, "environment": 0.1},
            "sensor_off": {"execution": 0.1, "environment": 0.9},
        },
    }
    scores = score_experiments(prior, experiments)
    assert scores[0].action == "diagnostic"
    assert scores[0].information_gain > scores[1].information_gain
    assert scores[1].information_gain == pytest.approx(0.0, abs=1e-12)


def test_experiment_utility_penalizes_cost_and_risk() -> None:
    prior = {"h1": 0.5, "h2": 0.5}
    experiments = {
        "high_info": {
            "a": {"h1": 0.99, "h2": 0.01},
            "b": {"h1": 0.01, "h2": 0.99},
        },
        "safe": {
            "a": {"h1": 0.8, "h2": 0.2},
            "b": {"h1": 0.2, "h2": 0.8},
        },
    }
    scores = score_experiments(
        prior, experiments, costs={"high_info": 10.0},
        risks={"high_info": 1.0}, cost_weight=0.2, risk_weight=1.0,
    )
    assert scores[0].action == "safe"


def test_experiment_model_rejects_invalid_likelihoods() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        score_experiments(
            {"h1": 0.5, "h2": 0.5},
            {"bad": {"outcome": {"h1": 0.8, "h2": 0.8}}},
        )


def test_counterexample_search_is_bounded_and_reproducible() -> None:
    found = generate_counterexamples(
        list(range(10)),
        predict=lambda value: value % 2,
        evaluate=lambda value: 1 if value in (2, 5, 7) else 0,
        max_results=2,
    )
    assert [item.candidate for item in found] == [1, 2]
    assert found[0].predicted == 1
    assert found[0].observed == 0


def test_counterexample_search_validates_limit_and_empty_result() -> None:
    with pytest.raises(ValueError, match="max_results"):
        generate_counterexamples([1], int, int, max_results=0)
    assert generate_counterexamples([1, 2], int, int) == []
