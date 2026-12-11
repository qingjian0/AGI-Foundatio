from __future__ import annotations

import pytest

from agi_ai.reliability_diagnostics import (
    compare_sensor_calibration_windows,
    paired_failure_association,
)


def test_large_time_shift_is_flagged_as_calibration_drift() -> None:
    result = compare_sensor_calibration_windows(
        [1] * 90 + [0] * 10 + [1] * 20 + [0] * 80,
        [1] * 10 + [0] * 90 + [1] * 80 + [0] * 20,
    )
    assert result["sensitivity_drift_detected"] is True
    assert result["false_positive_drift_detected"] is True
    assert result["drift_detected"] is True


def test_overlapping_windows_are_not_reported_as_drift() -> None:
    result = compare_sensor_calibration_windows(
        ([1] * 90 + [0] * 10) * 2,
        ([1] * 10 + [0] * 90) * 2,
    )
    assert result["drift_detected"] is False
    assert "do not establish stability" in result["interpretation"]


def test_drift_detector_rejects_bad_windows_and_confidence() -> None:
    with pytest.raises(ValueError, match="split_fraction"):
        compare_sensor_calibration_windows([1, 1, 0, 0], [1, 0, 0, 0], split_fraction=1.0)
    with pytest.raises(ValueError, match="at least two"):
        compare_sensor_calibration_windows([1, 0, 1, 0], [1, 0, 1, 0], split_fraction=0.25)


def test_perfect_common_mode_failures_exceed_independence_baseline() -> None:
    failures = ([1, 1, 0, 0] * 25)
    result = paired_failure_association(failures, failures)
    assert result["joint_failure_rate"] == pytest.approx(0.5)
    assert result["independence_expected_joint_rate"] == pytest.approx(0.25)
    assert result["joint_failure_lift"] == pytest.approx(2.0)
    assert result["phi_correlation"] == pytest.approx(1.0)


def test_independent_balanced_failures_have_unit_lift() -> None:
    failures_a = [1, 1, 0, 0] * 25
    failures_b = [1, 0, 1, 0] * 25
    result = paired_failure_association(failures_a, failures_b)
    assert result["joint_failure_rate"] == pytest.approx(0.25)
    assert result["joint_failure_lift"] == pytest.approx(1.0)
    assert result["phi_correlation"] == pytest.approx(0.0)


def test_common_mode_metrics_validate_pairs_and_constant_streams() -> None:
    with pytest.raises(ValueError, match="paired"):
        paired_failure_association([0, 1], [0])
    result = paired_failure_association([0, 0, 0], [0, 0, 0])
    assert result["joint_failure_lift"] is None
    assert result["phi_correlation"] is None
