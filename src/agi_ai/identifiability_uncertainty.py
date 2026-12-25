"""Finite-sample uncertainty bounds for binary latent-rate identification.

Four Hoeffding bounds with a Bonferroni allocation provide simultaneous
finite-sample coverage under independent bounded sampling within each stream.
"""
from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from math import log, sqrt

from agi_ai.identifiability import (
    calibrate_sensor,
    estimate_execution_environment_rates,
)


def _hoeffding_interval(
    values: Sequence[int], failure_probability: float, name: str
) -> tuple[float, float]:
    """Return a two-sided Hoeffding interval for the mean of binary samples."""
    if not values:
        raise ValueError(f"{name} must contain at least one observation")
    if any(value not in (0, 1) for value in values):
        raise ValueError(f"{name} must contain only binary values 0 or 1")
    if not 0.0 < failure_probability < 1.0:
        raise ValueError("failure_probability must be in (0, 1)")

    trials = len(values)
    rate = sum(values) / trials
    radius = sqrt(log(2.0 / failure_probability) / (2.0 * trials))
    return max(0.0, rate - radius), min(1.0, rate + radius)


def _execution_probability_bounds(
    alpha_interval: tuple[float, float],
    beta_interval: tuple[float, float],
    sensor_interval: tuple[float, float],
) -> tuple[float, float]:
    """Propagate a rectangular uncertainty set through p=(z-beta)/(alpha-beta)."""
    alpha_low, alpha_high = alpha_interval
    beta_low, beta_high = beta_interval
    denominator_low = alpha_low - beta_high
    denominator_high = alpha_high - beta_low
    if denominator_low <= 0.0 <= denominator_high:
        raise ValueError(
            "calibration uncertainty includes zero sensor separation; "
            "execution probability is not bounded"
        )

    values = [
        (sensor_rate - beta_rate) / (alpha_rate - beta_rate)
        for alpha_rate, beta_rate, sensor_rate in product(
            alpha_interval, beta_interval, sensor_interval
        )
    ]
    lower = max(0.0, min(values))
    upper = min(1.0, max(values))
    if lower > upper or min(values) > 1.0 or max(values) < 0.0:
        raise ValueError("uncertainty region has no physically valid execution probability")
    return lower, upper


def estimate_identifiability_intervals(
    sensor_observations: Sequence[int],
    outcome_observations: Sequence[int],
    known_on: Sequence[int],
    known_off: Sequence[int],
    *,
    confidence_level: float = 0.95,
    min_sensor_separation: float = 0.05,
) -> dict[str, float | int | str | tuple[float, float]]:
    """Estimate p/q and conservative simultaneous finite-sample bounds.

    Four marginal means are bounded: sensor sensitivity alpha, false-positive
    rate beta, observed sensor-positive rate z, and outcome-success rate y.
    Hoeffding bounds with a Bonferroni error allocation form a simultaneous
    rectangle. The rectangle is propagated through p=(z-beta)/(alpha-beta),
    then q=y/p. The bounds are conservative and distribution-free for
    independent samples in [0, 1] within each stream.

    This guarantee does not cover serially dependent observations or drift.
    """
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")

    calibration = calibrate_sensor(known_on, known_off)
    point = estimate_execution_environment_rates(
        sensor_observations,
        outcome_observations,
        calibration,
        min_sensor_separation=min_sensor_separation,
    )

    # A union bound across four streams gives joint coverage >= confidence_level.
    marginal_failure_probability = (1.0 - confidence_level) / 4.0
    alpha_interval = _hoeffding_interval(
        known_on, marginal_failure_probability, "known_on"
    )
    beta_interval = _hoeffding_interval(
        known_off, marginal_failure_probability, "known_off"
    )
    sensor_interval = _hoeffding_interval(
        sensor_observations, marginal_failure_probability, "sensor_observations"
    )
    outcome_interval = _hoeffding_interval(
        outcome_observations, marginal_failure_probability, "outcome_observations"
    )

    execution_interval = _execution_probability_bounds(
        alpha_interval, beta_interval, sensor_interval
    )
    p_low, p_high = execution_interval
    y_low, y_high = outcome_interval
    if p_high <= 0.0:
        raise ValueError("execution probability interval excludes positive values")

    response_low = y_low / p_high
    response_high = 1.0 if p_low <= 0.0 else y_high / p_low
    response_low = max(0.0, response_low)
    response_high = min(1.0, response_high)
    if response_low > 1.0 or response_low > response_high:
        raise ValueError("uncertainty region has no physically valid environment response rate")

    return {
        "method": "Bonferroni-Hoeffding bounds with conservative ratio propagation",
        "confidence_level": confidence_level,
        "execution_probability": float(point["execution_probability"]),
        "execution_probability_interval": execution_interval,
        "environment_response_probability": float(
            point["environment_response_probability"]
        ),
        "environment_response_probability_interval": (
            response_low,
            response_high,
        ),
        "sensor_sensitivity_interval": alpha_interval,
        "sensor_false_positive_interval": beta_interval,
        "sensor_positive_rate_interval": sensor_interval,
        "outcome_success_rate_interval": outcome_interval,
        "calibration_n_on": calibration.n_on,
        "calibration_n_off": calibration.n_off,
        "observation_count": len(sensor_observations),
    }
