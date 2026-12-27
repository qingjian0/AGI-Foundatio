from __future__ import annotations

import pytest

from agi_ai.identifiability import (
    SensorCalibration,
    calibrate_sensor,
    estimate_execution_environment_rates,
)


def test_calibration_and_latent_rate_recovery() -> None:
    calibration = calibrate_sensor([1] * 90 + [0] * 10, [1] * 10 + [0] * 90)
    result = estimate_execution_environment_rates(
        [1] * 58 + [0] * 42,
        [1] * 45 + [0] * 55,
        calibration,
    )
    assert result["execution_probability"] == pytest.approx(0.6)
    assert result["environment_response_probability"] == pytest.approx(0.75)


def test_calibration_records_sample_counts() -> None:
    result = calibrate_sensor([1, 1, 0], [0, 0, 1])
    assert result.alpha == pytest.approx(2 / 3)
    assert result.beta == pytest.approx(1 / 3)
    assert result.n_on == result.n_off == 3


def test_uninformative_sensor_is_rejected() -> None:
    calibration = SensorCalibration(alpha=0.5, beta=0.5, n_on=100, n_off=100)
    with pytest.raises(ValueError, match="weakly informative"):
        estimate_execution_environment_rates([0, 1], [0, 1], calibration)


def test_unpaired_observations_are_rejected() -> None:
    calibration = SensorCalibration(alpha=0.9, beta=0.1, n_on=10, n_off=10)
    with pytest.raises(ValueError, match="must be paired"):
        estimate_execution_environment_rates([0, 1], [1], calibration)


def test_non_binary_calibration_data_are_rejected() -> None:
    with pytest.raises(ValueError, match="binary"):
        calibrate_sensor([0, 2], [0, 1])


def test_incompatible_observation_rate_is_not_silently_clipped() -> None:
    calibration = SensorCalibration(alpha=0.9, beta=0.1, n_on=100, n_off=100)
    with pytest.raises(ValueError, match="outside"):
        estimate_execution_environment_rates([0, 0, 0, 0], [0, 0, 0, 0], calibration)


def test_invalid_calibration_probabilities_are_rejected() -> None:
    with pytest.raises(ValueError, match="alpha"):
        SensorCalibration(alpha=1.1, beta=0.1, n_on=10, n_off=10)
