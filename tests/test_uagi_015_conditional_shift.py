from __future__ import annotations

import pytest

from agi_ai.uagi_015_conditional_shift import (
    _calibrate_score_threshold,
    _conditional_residual_score,
    _joint_input_total_variation,
    run_uagi_015_benchmark,
)
from agi_ai.mechanism_discovery import MechanismCase


def test_calibration_reports_unmet_target_without_claiming_success() -> None:
    result = _calibrate_score_threshold(
        "test_score", [0.8, 0.9, 1.0], [0.1, 0.2, 0.3],
        target_false_alarm_rate=0.0,
    )
    assert result.selected_threshold == 0.3
    assert result.calibration_false_alarm_rate == 1.0
    assert not result.target_met


def test_joint_total_variation_detects_recombined_inputs_with_same_marginals() -> None:
    full = [
        MechanismCase({"c": c}, {"x": x}, 0.0)
        for c, x in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
    ]
    diagonal = [
        MechanismCase({"c": c}, {"x": c}, 0.0)
        for c in (-1.0, 1.0)
    ]
    assert _joint_input_total_variation(full, full) == 0.0
    assert _joint_input_total_variation(full, diagonal) == 0.5
    assert {case.context["c"] for case in full} == {
        case.context["c"] for case in diagonal
    }
    assert {case.intervention["x"] for case in full} == {
        case.intervention["x"] for case in diagonal
    }


def test_conditional_cell_score_detects_interaction_hidden_from_marginal() -> None:
    stable = [
        MechanismCase({"c": c}, {"x": x}, c + noise)
        for c, x, noise in [
            (-1.0, -1.0, 0.5),
            (-1.0, 1.0, -0.5),
            (1.0, -1.0, -0.5),
            (1.0, 1.0, 0.5),
        ]
    ]
    shifted = [
        MechanismCase(
            {"c": c}, {"x": x}, c + 0.5 * c * x
        )
        for c, x in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
    ]
    assert _conditional_residual_score(stable) == 0.5
    assert _conditional_residual_score(shifted) == 0.5


def test_benchmark_falsifies_marginal_ks_guard_and_tests_combined_guard() -> None:
    report = run_uagi_015_benchmark(
        tuple(range(30)),
        sample_count=64,
        calibration_trials=200,
        validation_trials=200,
    )
    summaries = {summary.condition: summary for summary in report.summaries}
    stable = summaries["stable_control"]
    interaction = summaries["conditional_interaction_shift"]
    joint = summaries["joint_distribution_shift"]

    for calibration in (
        report.marginal_ks_calibration,
        report.conditional_calibration,
        report.joint_input_calibration,
    ):
        assert calibration.target_met
        assert calibration.calibration_false_alarm_rate <= 0.05
    for validation in (
        report.marginal_ks_validation,
        report.conditional_validation,
        report.joint_input_validation,
    ):
        assert validation.false_alarm_rate <= 0.10

    assert stable.marginal_support_coverage_rate == 1.0
    assert stable.marginal_ks_alarm_rate == 0.0
    assert stable.conditional_residual_alarm_rate == 0.0
    assert stable.joint_input_alarm_rate == 0.0
    assert stable.combined_guard_acceptance_rate == 1.0

    assert interaction.marginal_support_coverage_rate == 1.0
    assert interaction.mean_marginal_residual_ks_distance == 0.0
    assert interaction.marginal_ks_alarm_rate == 0.0
    assert interaction.legacy_guard_acceptance_rate == 1.0
    assert interaction.marginal_ks_guard_acceptance_rate == 1.0
    assert interaction.conditional_residual_alarm_rate == 1.0
    assert interaction.combined_guard_acceptance_rate == 0.0

    assert joint.marginal_support_coverage_rate == 1.0
    assert joint.mean_marginal_residual_ks_distance == 0.0
    assert joint.marginal_ks_alarm_rate == 0.0
    assert joint.legacy_guard_acceptance_rate == 1.0
    assert joint.joint_input_alarm_rate == 1.0
    assert joint.combined_guard_acceptance_rate == 0.0


def test_benchmark_is_deterministic_and_validates_configuration() -> None:
    kwargs = {
        "sample_count": 32,
        "calibration_trials": 40,
        "validation_trials": 40,
    }
    first = run_uagi_015_benchmark((1, 2, 3), **kwargs)
    second = run_uagi_015_benchmark((1, 2, 3), **kwargs)
    assert first == second
    assert len(first.rows) == 3
    with pytest.raises(ValueError, match="non-empty and unique"):
        run_uagi_015_benchmark(())
    with pytest.raises(ValueError, match="multiple of 4"):
        run_uagi_015_benchmark((1,), sample_count=18)
    with pytest.raises(ValueError, match="at least 20"):
        run_uagi_015_benchmark((1,), calibration_trials=5)


def test_score_calibration_rejects_non_finite_or_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="null scores"):
        _calibrate_score_threshold(
            "test_score", [], [0.1], target_false_alarm_rate=0.05
        )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _calibrate_score_threshold(
            "test_score", [1.2], [0.1], target_false_alarm_rate=0.05
        )
    with pytest.raises(ValueError, match="threshold_grid"):
        _calibrate_score_threshold(
            "test_score", [0.1], [], target_false_alarm_rate=0.05
        )
