from __future__ import annotations

import pytest

from agi_ai.threshold_calibration import calibrate_threshold, validate_threshold


@pytest.mark.parametrize("detector", ["cusum", "page_hinkley"])
def test_calibration_selects_smallest_threshold_meeting_null_target(detector: str) -> None:
    null_sequences = [[0.0] * 30 for _ in range(8)]
    result = calibrate_threshold(
        null_sequences, [4.0, 0.5, 2.0], detector=detector,
        target_false_alarm_rate=0.05,
    )
    assert result.selected_threshold == 0.5
    assert result.calibration_false_alarm_rate == 0.0
    assert result.target_met is True
    assert result.trials == 8
    assert result.horizon == 30


def test_calibration_reports_unmet_target_instead_of_claiming_success() -> None:
    sequences = [[10.0] * 20 for _ in range(5)]
    result = calibrate_threshold(
        sequences, [0.1, 0.2], detector="cusum",
        target_false_alarm_rate=0.0,
    )
    assert result.selected_threshold == 0.2
    assert result.target_met is False
    assert result.calibration_false_alarm_rate == 1.0


def test_validation_is_separate_and_uses_frozen_threshold() -> None:
    calibration = [[0.0] * 20 for _ in range(4)]
    held_out = [[0.0] * 20 for _ in range(3)]
    selected = calibrate_threshold(
        calibration, [0.5, 1.0], detector="page_hinkley"
    )
    report = validate_threshold(
        held_out, selected.selected_threshold, detector="page_hinkley"
    )
    assert report.trials == 3
    assert report.false_alarm_rate == 0.0
    assert report.threshold == selected.selected_threshold


def test_calibration_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="shared"):
        calibrate_threshold([[0.0], [0.0, 1.0]], [1.0], detector="cusum")
    with pytest.raises(ValueError, match="finite"):
        calibrate_threshold([[float("nan")]], [1.0], detector="cusum")
    with pytest.raises(ValueError, match="target_false_alarm_rate"):
        calibrate_threshold([[0.0]], [1.0], detector="cusum",
                            target_false_alarm_rate=1.5)
    with pytest.raises(ValueError, match="threshold"):
        calibrate_threshold([[0.0]], [0.0], detector="cusum")
