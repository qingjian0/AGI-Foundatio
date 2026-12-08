from __future__ import annotations

import pytest

from agi_ai.uagi_014_mechanism_shift import (
    calibrate_residual_shift_threshold,
    run_uagi_014_benchmark,
    two_sample_ks_distance,
    validate_residual_shift_threshold,
)


def test_two_sample_ks_distance_handles_identical_and_shifted_samples() -> None:
    assert two_sample_ks_distance([0.0, 1.0, 2.0], [0.0, 1.0, 2.0]) == 0.0
    assert two_sample_ks_distance([0.0, 0.1, 0.2], [2.0, 2.1, 2.2]) == 1.0


def test_empirical_calibration_and_frozen_validation_are_separate() -> None:
    calibration = calibrate_residual_shift_threshold(
        [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        target_false_alarm_rate=0.20,
    )
    assert calibration.selected_threshold == 0.4
    assert calibration.calibration_false_alarm_rate == 0.2
    assert calibration.target_met
    validation = validate_residual_shift_threshold([0.1, 0.2, 0.5], 0.4)
    assert validation.false_alarm_rate == pytest.approx(1 / 3)
    assert validation.threshold == 0.4


def test_calibration_reports_unmet_target_without_claiming_success() -> None:
    result = calibrate_residual_shift_threshold(
        [0.9, 0.9, 0.9], [0.1, 0.2, 0.3], target_false_alarm_rate=0.0
    )
    assert result.selected_threshold == 0.3
    assert result.calibration_false_alarm_rate == 1.0
    assert not result.target_met


def test_same_support_mechanism_shift_defeats_support_only_guard() -> None:
    report = run_uagi_014_benchmark(
        tuple(range(12)),
        sample_count=64,
        calibration_trials=120,
        validation_trials=120,
    )
    summaries = {summary.condition: summary for summary in report.summaries}
    stable = summaries["stable_in_grammar"]
    changed = summaries["same_support_mechanism_shift"]
    omitted = summaries["omitted_x5_extrapolation"]

    assert report.calibration.target_met
    assert report.calibration.calibration_false_alarm_rate <= 0.05
    assert report.validation.false_alarm_rate <= 0.15
    assert stable.support_coverage_rate == 1.0
    assert changed.support_coverage_rate == 1.0
    assert changed.legacy_guard_acceptance_rate >= 0.90
    assert changed.residual_shift_alarm_rate >= 0.75
    assert changed.residual_guard_acceptance_rate <= 0.25
    assert stable.residual_guard_acceptance_rate >= 0.75
    assert omitted.support_coverage_rate == 0.0
    assert omitted.legacy_guard_acceptance_rate == 0.0
    assert omitted.residual_guard_acceptance_rate == 0.0


def test_benchmark_is_deterministic_and_rejects_invalid_configuration() -> None:
    first = run_uagi_014_benchmark(
        (2, 5), sample_count=32, calibration_trials=40, validation_trials=40
    )
    second = run_uagi_014_benchmark(
        (2, 5), sample_count=32, calibration_trials=40, validation_trials=40
    )
    assert first == second
    assert len(first.rows) == 6
    with pytest.raises(ValueError, match="non-empty and unique"):
        run_uagi_014_benchmark(())
    with pytest.raises(ValueError, match="sample_count"):
        run_uagi_014_benchmark((1,), sample_count=4)
    with pytest.raises(ValueError, match="at least 20"):
        run_uagi_014_benchmark((1,), calibration_trials=5)


def test_ks_and_calibration_reject_non_finite_or_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="finite"):
        two_sample_ks_distance([0.0, float("nan")], [0.0])
    with pytest.raises(ValueError, match="threshold_grid"):
        calibrate_residual_shift_threshold([0.1], [])
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        calibrate_residual_shift_threshold([0.1], [1.1])
    with pytest.raises(ValueError, match="target_false_alarm_rate"):
        calibrate_residual_shift_threshold([0.1], [0.5], target_false_alarm_rate=2.0)
    with pytest.raises(ValueError, match="threshold"):
        validate_residual_shift_threshold([0.1], -0.1)
