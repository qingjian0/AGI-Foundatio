"""Identification helpers for latent execution/environment reliability.

Valid only under the documented binary model and independently calibrated
intervention channel. This module intentionally rejects non-identifiable data.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass


def _binary_rate(values: Sequence[int], name: str) -> float:
    if not values:
        raise ValueError(f"{name} must contain at least one observation")
    if any(value not in (0, 1) for value in values):
        raise ValueError(f"{name} must contain only binary values 0 or 1")
    return sum(values) / len(values)


@dataclass(frozen=True)
class SensorCalibration:
    """Empirical sensor sensitivity and false-positive rate."""

    alpha: float
    beta: float
    n_on: int
    n_off: int

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError("beta must be in [0, 1]")
        if self.n_on < 1 or self.n_off < 1:
            raise ValueError("calibration sample counts must be positive")


def calibrate_sensor(
    known_on: Sequence[int],
    known_off: Sequence[int],
) -> SensorCalibration:
    """Estimate alpha=P(Z=1|do(A=1)) and beta=P(Z=1|do(A=0)).

    The caller must ensure that on/off labels come from an independent,
    trusted intervention channel rather than the sensor being calibrated.
    """
    alpha = _binary_rate(known_on, "known_on")
    beta = _binary_rate(known_off, "known_off")
    return SensorCalibration(alpha, beta, len(known_on), len(known_off))


def estimate_execution_environment_rates(
    sensor_observations: Sequence[int],
    outcome_observations: Sequence[int],
    calibration: SensorCalibration,
    *,
    min_sensor_separation: float = 0.05,
) -> dict[str, float | int]:
    """Estimate execution p and environment response q from marginal rates.

    Uses P(Z=1)=beta+(alpha-beta)p and P(Y=1)=p*q.
    Raises rather than clipping when data are incompatible with the model
    or the calibrated sensor is insufficiently informative.
    """
    if len(sensor_observations) != len(outcome_observations):
        raise ValueError("sensor and outcome observations must be paired")
    if not 0.0 < min_sensor_separation <= 1.0:
        raise ValueError("min_sensor_separation must be in (0, 1]")

    z_rate = _binary_rate(sensor_observations, "sensor_observations")
    y_rate = _binary_rate(outcome_observations, "outcome_observations")
    separation = calibration.alpha - calibration.beta
    if abs(separation) < min_sensor_separation:
        raise ValueError("sensor calibration is weakly informative; p is not identifiable")

    p = (z_rate - calibration.beta) / separation
    tolerance = 1e-12
    if p <= tolerance or p > 1.0 + tolerance:
        raise ValueError("observed sensor rate implies execution probability outside (0, 1]")
    p = min(p, 1.0)
    q = y_rate / p
    if q < -tolerance or q > 1.0 + tolerance:
        raise ValueError("observed outcome rate is incompatible with the binary model")
    q = min(max(q, 0.0), 1.0)

    return {
        "execution_probability": p,
        "environment_response_probability": q,
        "sensor_positive_rate": z_rate,
        "outcome_success_rate": y_rate,
        "calibration_separation": abs(separation),
        "calibration_n_on": calibration.n_on,
        "calibration_n_off": calibration.n_off,
        "observation_count": len(sensor_observations),
    }


def calibration_to_dict(calibration: SensorCalibration) -> dict[str, float | int]:
    """Return a JSON-serializable calibration record."""
    return asdict(calibration)
