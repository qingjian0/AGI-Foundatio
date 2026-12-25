from __future__ import annotations

import pytest

from agi_ai.falsification import (
    evaluate_mechanism_revision,
    shrink_counterexample,
)


def test_shrinker_reduces_failure_to_one_minimal_case() -> None:
    result = shrink_counterexample(
        16,
        shrink=lambda value: [value // 2, value - 1] if value > 0 else [],
        is_failure=lambda value: value > 2,
    )
    assert result.original == 16
    assert result.reduced == 3
    assert result.is_1_minimal is True
    assert result.budget_exhausted is False
    assert result.evaluations > 0


def test_shrinker_respects_evaluation_budget() -> None:
    result = shrink_counterexample(
        64,
        shrink=lambda value: [value // 2, value - 1],
        is_failure=lambda value: value > 1,
        max_evaluations=1,
    )
    assert result.evaluations == 1
    assert result.budget_exhausted is True
    assert result.is_1_minimal is False


def test_shrinker_rejects_non_failure_and_invalid_budget() -> None:
    with pytest.raises(ValueError, match="initial case"):
        shrink_counterexample(0, lambda value: [], lambda value: False)
    with pytest.raises(ValueError, match="max_evaluations"):
        shrink_counterexample(1, lambda value: [], lambda value: True, max_evaluations=0)


def test_revision_gate_accepts_held_out_fixes_without_regressions() -> None:
    cases = [0, 1, 2, 3]
    report = evaluate_mechanism_revision(
        cases,
        oracle=lambda value: value % 2,
        baseline_predict=lambda value: 0,
        candidate_predict=lambda value: value % 2,
        minimum_improvement=0.5,
    )
    assert report.accepted is True
    assert report.baseline_accuracy == pytest.approx(0.5)
    assert report.candidate_accuracy == pytest.approx(1.0)
    assert report.fixed_indices == (1, 3)
    assert report.regression_indices == ()


def test_revision_gate_rejects_regressions_even_if_net_score_is_positive() -> None:
    cases = [0, 1, 2, 3, 4]
    oracle = lambda value: value % 2
    baseline = lambda value: value % 2 if value != 4 else 0
    candidate = lambda value: 1 - (value % 2) if value == 0 else baseline(value)
    report = evaluate_mechanism_revision(cases, oracle, baseline, candidate)
    assert report.accepted is False
    assert report.regression_indices == (0,)
    assert report.fixed_indices == ()


def test_revision_gate_rejects_empty_data_and_invalid_thresholds() -> None:
    with pytest.raises(ValueError, match="held-out"):
        evaluate_mechanism_revision([], int, int, int)
    with pytest.raises(ValueError, match="minimum_improvement"):
        evaluate_mechanism_revision(
            [1], int, int, int, minimum_improvement=1.1
        )
    with pytest.raises(ValueError, match="max_regressions"):
        evaluate_mechanism_revision([1], int, int, int, max_regressions=-1)
