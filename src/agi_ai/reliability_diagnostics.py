"""Diagnostics for sensor calibration drift and paired common-mode failures.

These routines provide statistical alarms and descriptive association only.
They do not identify causal failure mechanisms.
"""
from __future__ import annotations

from collections.abc import Sequence

from agi_ai.identifiability_uncertainty import _hoeffding_interval


def _validate_binary(values: Sequence[int], name: str) -> None:
    if len(values) < 4:
        raise ValueError(f"{name} must contain at least four time-ordered observations")
    if any(value not in (0, 1) for value in values):
        raise ValueError(f"{name} must contain only binary values 0 or 1")


def _intervals_are_disjoint(
    first: tuple[float, float],
    second: tuple[float, float],
) -> bool:
    return first[1] < second[0] or second[1] < first[0]


def compare_sensor_calibration_windows(
    known_on: Sequence[int],
    known_off: Sequence[int],
    *,
    split_fraction: float = 0.5,
    confidence_level: float = 0.95,
) -> dict[str, float | int | bool | tuple[float, float] | str]:
    """Compare early and late sensitivity / false-positive calibration rates.

    The samples must be ordered by acquisition time and independently sampled
    within each window. Four Hoeffding intervals receive a Bonferroni allocation.
    Non-overlap is reported as evidence of calibration drift; overlap is not
    evidence that drift is absent.
    """
    _validate_binary(known_on, "known_on")
    _validate_binary(known_off, "known_off")
    if not 0.0 < split_fraction < 1.0:
        raise ValueError("split_fraction must be in (0, 1)")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")

    on_split = int(len(known_on) * split_fraction)
    off_split = int(len(known_off) * split_fraction)
    if min(on_split, len(known_on) - on_split, off_split, len(known_off) - off_split) < 2:
        raise ValueError("each calibration window must contain at least two observations")

    on_early, on_late = known_on[:on_split], known_on[on_split:]
    off_early, off_late = known_off[:off_split], known_off[off_split:]
    marginal_failure_probability = (1.0 - confidence_level) / 4.0

    alpha_early_interval = _hoeffding_interval(
        on_early, marginal_failure_probability, "known_on_early"
    )
    alpha_late_interval = _hoeffding_interval(
        on_late, marginal_failure_probability, "known_on_late"
    )
    beta_early_interval = _hoeffding_interval(
        off_early, marginal_failure_probability, "known_off_early"
    )
    beta_late_interval = _hoeffding_interval(
        off_late, marginal_failure_probability, "known_off_late"
    )

    sensitivity_drift = _intervals_are_disjoint(
        alpha_early_interval, alpha_late_interval
    )
    false_positive_drift = _intervals_are_disjoint(
        beta_early_interval, beta_late_interval
    )
    return {
        "method": "Bonferroni-Hoeffding window comparison",
        "confidence_level": confidence_level,
        "sensitivity_early": sum(on_early) / len(on_early),
        "sensitivity_late": sum(on_late) / len(on_late),
        "sensitivity_early_interval": alpha_early_interval,
        "sensitivity_late_interval": alpha_late_interval,
        "false_positive_early": sum(off_early) / len(off_early),
        "false_positive_late": sum(off_late) / len(off_late),
        "false_positive_early_interval": beta_early_interval,
        "false_positive_late_interval": beta_late_interval,
        "sensitivity_drift_detected": sensitivity_drift,
        "false_positive_drift_detected": false_positive_drift,
        "drift_detected": sensitivity_drift or false_positive_drift,
        "on_early_count": len(on_early),
        "on_late_count": len(on_late),
        "off_early_count": len(off_early),
        "off_late_count": len(off_late),
        "interpretation": (
            "non-overlapping intervals provide evidence of calibration drift; "
            "overlapping intervals do not establish stability"
        ),
    }


def paired_failure_association(
    failures_a: Sequence[int],
    failures_b: Sequence[int],
) -> dict[str, float | int | None | str]:
    """Describe association between paired binary failure streams.

    Reports the joint failure rate, independence baseline, excess joint rate,
    lift, and phi correlation. These are descriptive association metrics, not
    causal evidence that two components share a root cause.
    """
    if len(failures_a) != len(failures_b):
        raise ValueError("failure streams must be paired and have equal lengths")
    if not failures_a:
        raise ValueError("failure streams must contain at least one observation")
    for values, name in ((failures_a, "failures_a"), (failures_b, "failures_b")):
        if any(value not in (0, 1) for value in values):
            raise ValueError(f"{name} must contain only binary values 0 or 1")

    count = len(failures_a)
    rate_a = sum(failures_a) / count
    rate_b = sum(failures_b) / count
    joint_rate = sum(a == 1 and b == 1 for a, b in zip(failures_a, failures_b)) / count
    independence_rate = rate_a * rate_b
    excess_joint_rate = joint_rate - independence_rate

    variance_product = rate_a * (1.0 - rate_a) * rate_b * (1.0 - rate_b)
    phi = (
        excess_joint_rate / variance_product**0.5
        if variance_product > 0.0
        else None
    )
    lift = (
        joint_rate / independence_rate
        if independence_rate > 0.0
        else None
    )
    return {
        "paired_observation_count": count,
        "failure_rate_a": rate_a,
        "failure_rate_b": rate_b,
        "joint_failure_rate": joint_rate,
        "independence_expected_joint_rate": independence_rate,
        "excess_joint_failure_rate": excess_joint_rate,
        "joint_failure_lift": lift,
        "phi_correlation": phi,
        "interpretation": (
            "positive excess indicates more joint failures than the independence "
            "baseline; association alone does not establish a shared cause"
        ),
    }
