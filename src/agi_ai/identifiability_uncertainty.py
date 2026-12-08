"""Finite-sample uncertainty bounds for binary latent-rate identification.

The intervals use four Wilson score intervals with a Bonferroni correction.
Their joint coverage is at least the requested level under independent,
stationary Bernoulli sampling for each of the four observed/calibration rates.
"""
from __future__ import annotations

from itertools import product
from math import sqrt
from statistics import NormalDist
from typing import Sequence

from agi_ai.identifiability import (
    calibrate_sensor,
    estimate_execution_environment_rates,
)


def _wilson_interval(values: Sequence[int], z_score: float, name: str) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binary sample."""
    if not values:
        raise ValueError(f"{name} must contain at least one observation")
    if any(value not in (0, 1) for value in values):
        raise ValueError(f"{name} must contain only binary values 0 or 1")

    trials = len(values)
    rate = sum(values) / trials
    z_squared = z_score * z_score
    denominator = 1.0 + z_squared / trials
    center = (rate + z_squared / (2.0 * trials)) / denominator
    margin = (
        z_score
        * sqrt(rate * (1.0 - rate) / trials + z_squared / (4.0 * trials * trials))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _execution_probability_bounds(
    alpha_interval: tuple[float, float],
    beta_interval: tuple[float, float],
    sensor_interval: tuple[float, float],
) -> tuple[float, float]:
    """Propagate a rectangular uncertainty set through p=(z-beta)/(alpha-beta)."""
    alpha_low, alpha_high = alpha_interval
    beta_low, beta_high = beta_interval
    sensor_low, sensor_high = sensor_interval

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
    """Estimate p/q and conservative simultaneous confidence intervals.

    Four marginal rates are uncertain: sensor sensitivity alpha, false-positive
    rate beta, observed sensor-positive rate z, and outcome-success rate y.
    Bonferroni-adjusted Wilson intervals form a simultaneous rectangle. The
    rectangle is propagated through p=(z-beta)/(alpha-beta), then q=y/p.
    Physical parameter bounds [0, 1] are intersected only after checking that
    the uncertainty region overlaps the model's feasible parameter space.

    This is not valid for serially correlated observations or calibration drift.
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

    # Four intervals share the total error budget by the union bound.
    marginal_tail_probability = (1.0 - confidence_level) / 8.0
    z_score = NormalDist().inv_cdf(1.0 - marginal_tail_probability)

    alpha_interval = _wilson_interval(known_on, z_score, "known_on")
    beta_interval = _wilson_interval(known_off, z_score, "known_off")
    sensor_interval = _wilson_interval(
        sensor_observations, z_score, "sensor_observations"
    )
    outcome_interval = _wilson_interval(
        outcome_observations, z_score, "outcome_observations"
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
        "method": "Bonferroni-adjusted Wilson intervals with conservative ratio propagation",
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
