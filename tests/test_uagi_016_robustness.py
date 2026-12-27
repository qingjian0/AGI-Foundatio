from __future__ import annotations

import pytest

from agi_ai.uagi_016_robustness import (
    _calibrate_threshold,
    run_uagi_016_benchmark,
)


def test_threshold_calibration_reports_empirical_target() -> None:
    result = _calibrate_threshold(
        "test_metric", [0.8, 0.9, 1.0], target_false_alarm_rate=0.0
    )
    assert result.threshold == 1.0
    assert result.calibration_false_alarm_rate == 0.0
    assert result.target_met


def test_nuisance_matched_familywise_validation_is_bounded() -> None:
    report = run_uagi_016_benchmark(
        tuple(range(12)), sample_count=64,
        calibration_trials=160, validation_trials=160,
    )
    assert len(report.null_regimes) == 3
    for regime in report.null_regimes:
        assert regime.familywise_max.calibration_false_alarm_rate <= 0.05
        assert regime.calibration_familywise_rate <= 0.05
        assert regime.validation_familywise_rate <= 0.12


def test_latent_confounding_and_mechanism_shift_are_observationally_ambiguous() -> None:
    report = run_uagi_016_benchmark(
        tuple(range(12)), sample_count=64,
        calibration_trials=160, validation_trials=160,
    )
    confounded = [
        row for row in report.rows
        if row.condition == "latent_confounder_composition_shift"
    ]
    mechanism = [
        row for row in report.rows
        if row.condition == "mechanism_interaction_shift"
    ]
    assert len(confounded) == len(mechanism) == 12
    for left, right in zip(confounded, mechanism, strict=True):
        assert left.scores == right.scores
        assert left.naive_union_alarm == right.naive_union_alarm
        assert left.familywise_alarm == right.familywise_alarm
        assert left.scores.marginal_ks == 0.0
        assert left.scores.joint_input_tv == 0.0
        assert left.scores.conditional_residual > 0.0
    assert all(row.familywise_alarm for row in confounded)
    assert all(row.familywise_alarm for row in mechanism)


def test_joint_covariate_shift_is_not_a_response_mechanism_proof() -> None:
    report = run_uagi_016_benchmark(
        tuple(range(12)), sample_count=64,
        calibration_trials=160, validation_trials=160,
    )
    joint = [
        row for row in report.rows if row.condition == "joint_covariate_shift"
    ]
    assert len(joint) == 12
    assert all(row.scores.marginal_ks == 0.0 for row in joint)
    assert all(row.scores.conditional_residual == 0.0 for row in joint)
    assert all(row.scores.joint_input_tv == 0.5 for row in joint)
    assert all(row.joint_input_alarm for row in joint)
    assert all(row.familywise_alarm for row in joint)


def test_stable_controls_cover_all_nuisance_modes() -> None:
    report = run_uagi_016_benchmark(
        tuple(range(6)), sample_count=32,
        calibration_trials=40, validation_trials=40,
    )
    summaries = {item.condition: item for item in report.summaries}
    for mode in ("iid", "heteroscedastic", "dependent"):
        assert summaries[f"stable_{mode}_null"].trials == 6


def test_benchmark_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty and unique"):
        run_uagi_016_benchmark(())
    with pytest.raises(ValueError, match="multiple of 4"):
        run_uagi_016_benchmark((1,), sample_count=33)
    with pytest.raises(ValueError, match="at least 20"):
        run_uagi_016_benchmark((1,), calibration_trials=5)
    with pytest.raises(ValueError, match="target_false_alarm_rate"):
        run_uagi_016_benchmark((1,), target_false_alarm_rate=1.5)
