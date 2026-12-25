"""Empirical threshold selection with an explicit held-out validation split.

This is finite-sample calibration on caller-supplied null sequences, not a
distribution-free guarantee. Calibration and validation data must be disjoint.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from agi_ai.active_exploration import CUSUM, PageHinkley


@dataclass(frozen=True)
class ThresholdCalibration:
    detector: str
    selected_threshold: float
    calibration_false_alarm_rate: float
    target_false_alarm_rate: float
    target_met: bool
    trials: int
    horizon: int


@dataclass(frozen=True)
class ThresholdValidation:
    detector: str
    threshold: float
    false_alarm_rate: float
    trials: int
    horizon: int


def _validate_sequences(sequences: Sequence[Sequence[float]]) -> int:
    if not sequences:
        raise ValueError("at least one sequence is required")
    lengths = {len(sequence) for sequence in sequences}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) < 1:
        raise ValueError("sequences must have one shared, positive horizon")
    for sequence in sequences:
        if any(not math.isfinite(float(value)) for value in sequence):
            raise ValueError("observations must be finite")
    return next(iter(lengths))


def _alarm(
    detector: str,
    sequence: Sequence[float],
    threshold: float,
    *,
    target_mean: float,
    allowance: float,
    delta: float,
) -> bool:
    if detector == "cusum":
        monitor = CUSUM(target_mean, allowance, threshold)
    elif detector == "page_hinkley":
        monitor = PageHinkley(delta, threshold)
    else:
        raise ValueError("detector must be 'cusum' or 'page_hinkley'")
    return any(bool(monitor.update(value)["alarm"]) for value in sequence)


def calibrate_threshold(
    null_sequences: Sequence[Sequence[float]],
    threshold_grid: Sequence[float],
    *,
    detector: str,
    target_false_alarm_rate: float = 0.05,
    target_mean: float = 0.0,
    allowance: float = 0.25,
    delta: float = 0.05,
) -> ThresholdCalibration:
    """Choose the smallest grid threshold meeting the empirical null target."""
    horizon = _validate_sequences(null_sequences)
    if not threshold_grid:
        raise ValueError("threshold_grid must not be empty")
    target = float(target_false_alarm_rate)
    if not math.isfinite(target) or not 0.0 <= target <= 1.0:
        raise ValueError("target_false_alarm_rate must be in [0, 1]")
    grid = sorted({float(value) for value in threshold_grid})
    if any(not math.isfinite(value) or value <= 0.0 for value in grid):
        raise ValueError("threshold candidates must be finite and positive")
    if detector not in {"cusum", "page_hinkley"}:
        raise ValueError("detector must be 'cusum' or 'page_hinkley'")

    rates = []
    for threshold in grid:
        alarms = sum(_alarm(
            detector, sequence, threshold, target_mean=target_mean,
            allowance=allowance, delta=delta,
        ) for sequence in null_sequences)
        rates.append((threshold, alarms / len(null_sequences)))
    eligible = [(threshold, rate) for threshold, rate in rates if rate <= target]
    selected, rate = eligible[0] if eligible else rates[-1]
    return ThresholdCalibration(
        detector=detector,
        selected_threshold=selected,
        calibration_false_alarm_rate=rate,
        target_false_alarm_rate=target,
        target_met=bool(eligible),
        trials=len(null_sequences),
        horizon=horizon,
    )


def validate_threshold(
    null_sequences: Sequence[Sequence[float]],
    threshold: float,
    *,
    detector: str,
    target_mean: float = 0.0,
    allowance: float = 0.25,
    delta: float = 0.05,
) -> ThresholdValidation:
    """Measure a frozen threshold on independent, held-out null sequences."""
    horizon = _validate_sequences(null_sequences)
    threshold = float(threshold)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be finite and positive")
    alarms = sum(_alarm(
        detector, sequence, threshold, target_mean=target_mean,
        allowance=allowance, delta=delta,
    ) for sequence in null_sequences)
    return ThresholdValidation(
        detector=detector,
        threshold=threshold,
        false_alarm_rate=alarms / len(null_sequences),
        trials=len(null_sequences),
        horizon=horizon,
    )
