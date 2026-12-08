"""Same-support mechanism-shift detection with independent residual calibration.

The detector compares held-out residual distributions with a separate
same-mechanism reference split. Its empirical threshold is calibrated and
validated on disjoint null trials. This is a bounded synthetic diagnostic,
not a general causal-change detector.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import math
import random

from agi_ai.mechanism_discovery import MechanismCase


CONDITIONS = (
    "stable_in_grammar",
    "same_support_mechanism_shift",
    "omitted_x5_extrapolation",
)


@dataclass(frozen=True)
class ResidualShiftCalibration:
    selected_threshold: float
    calibration_false_alarm_rate: float
    target_false_alarm_rate: float
    target_met: bool
    trials: int


@dataclass(frozen=True)
class ResidualShiftValidation:
    threshold: float
    false_alarm_rate: float
    trials: int


@dataclass(frozen=True)
class MechanismShiftTrial:
    seed: int
    condition: str
    support_covered: bool
    residual_ks_distance: float
    residual_shift_alarm: bool
    discovery_admission: bool
    baseline_held_out_mse: float
    candidate_held_out_mse: float
    held_out_gain: float
    legacy_guard_acceptance: bool
    residual_guard_acceptance: bool


@dataclass(frozen=True)
class MechanismShiftSummary:
    condition: str
    trials: int
    support_coverage_rate: float
    residual_shift_alarm_rate: float
    legacy_guard_acceptance_rate: float
    residual_guard_acceptance_rate: float
    false_acceptance_rate: float
    false_rejection_rate: float
    mean_residual_ks_distance: float
    mean_held_out_gain: float


@dataclass(frozen=True)
class MechanismShiftBenchmarkReport:
    seeds: tuple[int, ...]
    sample_count: int
    minimum_held_out_gain: float
    calibration: ResidualShiftCalibration
    validation: ResidualShiftValidation
    rows: tuple[MechanismShiftTrial, ...]
    summaries: tuple[MechanismShiftSummary, ...]


def _finite_values(values: Sequence[float], label: str) -> list[float]:
    if not values:
        raise ValueError(f"{label} must not be empty")
    result = [float(value) for value in values]
    if any(not math.isfinite(value) for value in result):
        raise ValueError(f"{label} must contain only finite values")
    return result


def two_sample_ks_distance(
    reference: Sequence[float],
    evaluation: Sequence[float],
) -> float:
    """Return the two-sample Kolmogorov-Smirnov empirical CDF distance."""
    left = sorted(_finite_values(reference, "reference residuals"))
    right = sorted(_finite_values(evaluation, "evaluation residuals"))
    i = 0
    j = 0
    distance = 0.0
    while i < len(left) or j < len(right):
        left_value = left[i] if i < len(left) else math.inf
        right_value = right[j] if j < len(right) else math.inf
        value = min(left_value, right_value)
        while i < len(left) and left[i] <= value:
            i += 1
        while j < len(right) and right[j] <= value:
            j += 1
        distance = max(distance, abs(i / len(left) - j / len(right)))
    return distance


def calibrate_residual_shift_threshold(
    null_scores: Sequence[float],
    threshold_grid: Sequence[float],
    *,
    target_false_alarm_rate: float = 0.05,
) -> ResidualShiftCalibration:
    """Choose the smallest finite-grid threshold meeting the empirical null target."""
    scores = _finite_values(null_scores, "null scores")
    grid = sorted({float(value) for value in threshold_grid})
    if not grid:
        raise ValueError("threshold_grid must not be empty")
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in grid):
        raise ValueError("threshold candidates must be finite and in [0, 1]")
    target = float(target_false_alarm_rate)
    if not math.isfinite(target) or not 0.0 <= target <= 1.0:
        raise ValueError("target_false_alarm_rate must be in [0, 1]")
    if any(not 0.0 <= score <= 1.0 for score in scores):
        raise ValueError("KS scores must be in [0, 1]")

    rates = [
        (threshold, sum(score > threshold for score in scores) / len(scores))
        for threshold in grid
    ]
    eligible = [(threshold, rate) for threshold, rate in rates if rate <= target]
    selected, rate = eligible[0] if eligible else rates[-1]
    return ResidualShiftCalibration(
        selected_threshold=selected,
        calibration_false_alarm_rate=rate,
        target_false_alarm_rate=target,
        target_met=bool(eligible),
        trials=len(scores),
    )


def validate_residual_shift_threshold(
    null_scores: Sequence[float],
    threshold: float,
) -> ResidualShiftValidation:
    """Measure a frozen threshold on an independent set of null scores."""
    scores = _finite_values(null_scores, "validation scores")
    frozen = float(threshold)
    if not math.isfinite(frozen) or not 0.0 <= frozen <= 1.0:
        raise ValueError("threshold must be finite and in [0, 1]")
    if any(not 0.0 <= score <= 1.0 for score in scores):
        raise ValueError("KS scores must be in [0, 1]")
    return ResidualShiftValidation(
        threshold=frozen,
        false_alarm_rate=sum(score > frozen for score in scores) / len(scores),
        trials=len(scores),
    )


def _make_split(
    seed: int,
    sample_count: int,
    *,
    truth: str,
    x_min: float = -1.0,
    x_max: float = 1.0,
    noise_sd: float = 0.15,
) -> list[MechanismCase]:
    rng = random.Random(seed)
    cases = []
    for index in range(sample_count):
        fraction = index / (sample_count - 1)
        x = x_min + fraction * (x_max - x_min)
        context_value = math.cos(math.pi * x)
        if truth == "linear":
            signal = 1.25 * x
        elif truth == "shifted":
            signal = 1.25 * x + 1.6 * x**3
        elif truth == "x5":
            signal = 1.4 * x**5
        else:
            raise ValueError("unknown synthetic truth")
        outcome = signal + rng.gauss(0.0, noise_sd)
        cases.append(MechanismCase({"c": context_value}, {"x": x}, outcome))
    return cases


def _fit_linear_candidate(cases: Sequence[MechanismCase]) -> float:
    denominator = sum(float(case.intervention["x"]) ** 2 for case in cases)
    if denominator <= 1e-15:
        raise ValueError("discovery interventions must have non-zero squared energy")
    numerator = sum(
        float(case.intervention["x"]) * float(case.outcome)
        for case in cases
    )
    coefficient = numerator / denominator
    if not math.isfinite(coefficient):
        raise ValueError("fitted coefficient must be finite")
    return coefficient


def _residuals(
    cases: Sequence[MechanismCase],
    coefficient: float,
) -> list[float]:
    return [
        float(case.outcome) - coefficient * float(case.intervention["x"])
        for case in cases
    ]


def _mean_squared_error(
    cases: Sequence[MechanismCase],
    coefficient: float,
) -> float:
    residuals = _residuals(cases, coefficient)
    return sum(value * value for value in residuals) / len(residuals)


def _marginal_support_covered(
    reference: Sequence[MechanismCase],
    evaluation: Sequence[MechanismCase],
    *,
    relative_margin: float = 0.10,
) -> bool:
    """Check per-variable marginal ranges; this is not a joint-support test."""
    if not reference or not evaluation:
        raise ValueError("support splits must not be empty")
    reference_spaces = (reference[0].context, reference[0].intervention)
    evaluation_spaces = (evaluation[0].context, evaluation[0].intervention)
    for reference_space, evaluation_space in zip(
        reference_spaces, evaluation_spaces
    ):
        if reference_space.keys() != evaluation_space.keys():
            return False
        for name in reference_space:
            reference_values = [
                float(getattr(case, "context" if reference_space is reference[0].context
                              else "intervention")[name])
                for case in reference
            ]
            evaluation_values = [
                float(getattr(case, "context" if evaluation_space is evaluation[0].context
                              else "intervention")[name])
                for case in evaluation
            ]
            low = min(reference_values)
            high = max(reference_values)
            margin = relative_margin * (high - low)
            if any(value < low - margin or value > high + margin
                   for value in evaluation_values):
                return False
    return True


def _paired_null_score(seed: int, sample_count: int) -> float:
    train = _make_split(seed * 3 + 11, sample_count, truth="linear")
    reference = _make_split(seed * 3 + 12, sample_count, truth="linear")
    evaluation = _make_split(seed * 3 + 13, sample_count, truth="linear")
    coefficient = _fit_linear_candidate(train)
    return two_sample_ks_distance(
        _residuals(reference, coefficient),
        _residuals(evaluation, coefficient),
    )


def _summarize(
    condition: str,
    rows: Sequence[MechanismShiftTrial],
) -> MechanismShiftSummary:
    trials = len(rows)
    if not trials:
        raise ValueError("summary requires at least one trial")
    non_stable = condition != "stable_in_grammar"
    return MechanismShiftSummary(
        condition=condition,
        trials=trials,
        support_coverage_rate=sum(row.support_covered for row in rows) / trials,
        residual_shift_alarm_rate=sum(row.residual_shift_alarm for row in rows) / trials,
        legacy_guard_acceptance_rate=(
            sum(row.legacy_guard_acceptance for row in rows) / trials
        ),
        residual_guard_acceptance_rate=(
            sum(row.residual_guard_acceptance for row in rows) / trials
        ),
        false_acceptance_rate=(
            sum(row.residual_guard_acceptance for row in rows) / trials
            if non_stable else 0.0
        ),
        false_rejection_rate=(
            sum(not row.residual_guard_acceptance for row in rows) / trials
            if not non_stable else 0.0
        ),
        mean_residual_ks_distance=(
            sum(row.residual_ks_distance for row in rows) / trials
        ),
        mean_held_out_gain=sum(row.held_out_gain for row in rows) / trials,
    )


def run_uagi_014_benchmark(
    seeds: Sequence[int] = tuple(range(20)),
    *,
    sample_count: int = 64,
    calibration_trials: int = 200,
    validation_trials: int = 200,
    target_false_alarm_rate: float = 0.05,
    minimum_held_out_gain: float = 0.10,
) -> MechanismShiftBenchmarkReport:
    """Compare support-only and residual-shift guards on three synthetic regimes.

    The residual threshold uses only independent stable-null calibration trials.
    A second disjoint stable-null set measures its false-alarm rate. Main
    evaluation seeds are derived from a separate seed range.
    """
    normalized_seeds = tuple(seeds)
    if not normalized_seeds or len(set(normalized_seeds)) != len(normalized_seeds):
        raise ValueError("seeds must be non-empty and unique")
    if any(not isinstance(seed, int) for seed in normalized_seeds):
        raise ValueError("seeds must be integers")
    if sample_count < 8:
        raise ValueError("sample_count must be at least 8")
    if calibration_trials < 20 or validation_trials < 20:
        raise ValueError("calibration_trials and validation_trials must be at least 20")
    minimum_gain = float(minimum_held_out_gain)
    if not math.isfinite(minimum_gain) or minimum_gain < 0.0:
        raise ValueError("minimum_held_out_gain must be finite and non-negative")

    calibration_scores = [
        _paired_null_score(101_000_000 + index, sample_count)
        for index in range(calibration_trials)
    ]
    validation_scores = [
        _paired_null_score(202_000_000 + index, sample_count)
        for index in range(validation_trials)
    ]
    calibration = calibrate_residual_shift_threshold(
        calibration_scores,
        [index / 100.0 for index in range(101)],
        target_false_alarm_rate=target_false_alarm_rate,
    )
    validation = validate_residual_shift_threshold(
        validation_scores, calibration.selected_threshold
    )

    rows: list[MechanismShiftTrial] = []
    for seed in normalized_seeds:
        for condition_index, condition in enumerate(CONDITIONS):
            trial_seed = 303_000_000 + seed * 100_003 + condition_index * 997
            if condition == "omitted_x5_extrapolation":
                truth = "x5"
                evaluation_min, evaluation_max = 1.25, 1.80
            else:
                truth = "linear"
                evaluation_min, evaluation_max = -1.0, 1.0

            discovery = _make_split(
                trial_seed * 3 + 21, sample_count, truth=truth
            )
            reference = _make_split(
                trial_seed * 3 + 22, sample_count, truth=truth
            )
            evaluation_truth = (
                "shifted" if condition == "same_support_mechanism_shift" else truth
            )
            evaluation = _make_split(
                trial_seed * 3 + 23,
                sample_count,
                truth=evaluation_truth,
                x_min=evaluation_min,
                x_max=evaluation_max,
            )

            coefficient = _fit_linear_candidate(discovery)
            baseline_discovery = _mean_squared_error(discovery, 0.0)
            candidate_discovery = _mean_squared_error(discovery, coefficient)
            baseline_held = _mean_squared_error(evaluation, 0.0)
            candidate_held = _mean_squared_error(evaluation, coefficient)
            held_gain = baseline_held - candidate_held
            admitted = candidate_discovery < baseline_discovery - 1e-12
            support_covered = _marginal_support_covered(discovery, evaluation)
            residual_distance = two_sample_ks_distance(
                _residuals(reference, coefficient),
                _residuals(evaluation, coefficient),
            )
            alarm = residual_distance > calibration.selected_threshold
            legacy_accept = (
                admitted and support_covered and held_gain >= minimum_gain
            )
            residual_accept = legacy_accept and not alarm
            rows.append(
                MechanismShiftTrial(
                    seed=seed,
                    condition=condition,
                    support_covered=support_covered,
                    residual_ks_distance=residual_distance,
                    residual_shift_alarm=alarm,
                    discovery_admission=admitted,
                    baseline_held_out_mse=baseline_held,
                    candidate_held_out_mse=candidate_held,
                    held_out_gain=held_gain,
                    legacy_guard_acceptance=legacy_accept,
                    residual_guard_acceptance=residual_accept,
                )
            )

    summaries = tuple(
        _summarize(
            condition,
            [row for row in rows if row.condition == condition],
        )
        for condition in CONDITIONS
    )
    return MechanismShiftBenchmarkReport(
        seeds=normalized_seeds,
        sample_count=sample_count,
        minimum_held_out_gain=minimum_gain,
        calibration=calibration,
        validation=validation,
        rows=tuple(rows),
        summaries=summaries,
    )
