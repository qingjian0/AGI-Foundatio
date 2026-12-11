"""Conditional and joint-distribution diagnostics for hidden mechanism shifts.

UAGI-015 constructs cases where marginal residual distributions are identical
while residuals become dependent on a context/intervention interaction. It
also tests joint input-distribution drift with unchanged one-dimensional
marginal ranges. All thresholds use independent empirical null calibration
and a second disjoint validation set. This remains a finite synthetic test.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from agi_ai.mechanism_discovery import MechanismCase
from agi_ai.uagi_014_mechanism_shift import two_sample_ks_distance

CONDITIONS = (
    "stable_control",
    "conditional_interaction_shift",
    "joint_distribution_shift",
)
CELL_KEYS = ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0))
RESIDUAL_SCALE = 0.5


@dataclass(frozen=True)
class ScoreCalibration:
    metric: str
    selected_threshold: float
    calibration_false_alarm_rate: float
    target_false_alarm_rate: float
    target_met: bool
    trials: int


@dataclass(frozen=True)
class ScoreValidation:
    metric: str
    threshold: float
    false_alarm_rate: float
    trials: int


@dataclass(frozen=True)
class ConditionalMechanismTrial:
    seed: int
    condition: str
    marginal_support_covered: bool
    marginal_residual_ks_distance: float
    conditional_residual_score: float
    joint_input_total_variation: float
    marginal_ks_alarm: bool
    conditional_residual_alarm: bool
    joint_input_alarm: bool
    discovery_admission: bool
    baseline_held_out_mse: float
    candidate_held_out_mse: float
    held_out_gain: float
    legacy_guard_acceptance: bool
    marginal_ks_guard_acceptance: bool
    combined_guard_acceptance: bool


@dataclass(frozen=True)
class ConditionalMechanismSummary:
    condition: str
    trials: int
    marginal_support_coverage_rate: float
    marginal_ks_alarm_rate: float
    conditional_residual_alarm_rate: float
    joint_input_alarm_rate: float
    legacy_guard_acceptance_rate: float
    marginal_ks_guard_acceptance_rate: float
    combined_guard_acceptance_rate: float
    false_acceptance_rate: float
    false_rejection_rate: float
    mean_marginal_residual_ks_distance: float
    mean_conditional_residual_score: float
    mean_joint_input_total_variation: float
    mean_held_out_gain: float


@dataclass(frozen=True)
class UAGI015BenchmarkReport:
    seeds: tuple[int, ...]
    sample_count: int
    minimum_held_out_gain: float
    target_false_alarm_rate: float
    marginal_ks_calibration: ScoreCalibration
    marginal_ks_validation: ScoreValidation
    conditional_calibration: ScoreCalibration
    conditional_validation: ScoreValidation
    joint_input_calibration: ScoreCalibration
    joint_input_validation: ScoreValidation
    rows: tuple[ConditionalMechanismTrial, ...]
    summaries: tuple[ConditionalMechanismSummary, ...]


def _validate_scores(scores: Sequence[float], label: str) -> list[float]:
    if not scores:
        raise ValueError(f"{label} must not be empty")
    normalized = [float(score) for score in scores]
    if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in normalized):
        raise ValueError(f"{label} must contain finite scores in [0, 1]")
    return normalized


def _calibrate_score_threshold(
    metric: str,
    null_scores: Sequence[float],
    threshold_grid: Sequence[float],
    *,
    target_false_alarm_rate: float,
) -> ScoreCalibration:
    scores = _validate_scores(null_scores, "null scores")
    grid = sorted({float(value) for value in threshold_grid})
    if not grid or any(
        not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in grid
    ):
        raise ValueError("threshold_grid must contain finite values in [0, 1]")
    target = float(target_false_alarm_rate)
    if not math.isfinite(target) or not 0.0 <= target <= 1.0:
        raise ValueError("target_false_alarm_rate must be in [0, 1]")
    rates = [
        (threshold, sum(score > threshold for score in scores) / len(scores))
        for threshold in grid
    ]
    eligible = [(threshold, rate) for threshold, rate in rates if rate <= target]
    selected, rate = eligible[0] if eligible else rates[-1]
    return ScoreCalibration(
        metric=metric,
        selected_threshold=selected,
        calibration_false_alarm_rate=rate,
        target_false_alarm_rate=target,
        target_met=bool(eligible),
        trials=len(scores),
    )


def _validate_score_threshold(
    metric: str,
    null_scores: Sequence[float],
    threshold: float,
) -> ScoreValidation:
    scores = _validate_scores(null_scores, "validation scores")
    frozen = float(threshold)
    if not math.isfinite(frozen) or not 0.0 <= frozen <= 1.0:
        raise ValueError("threshold must be finite and in [0, 1]")
    return ScoreValidation(
        metric=metric,
        threshold=frozen,
        false_alarm_rate=sum(score > frozen for score in scores) / len(scores),
        trials=len(scores),
    )


def _make_design(
    seed: int,
    sample_count: int,
    *,
    mode: str,
) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    if mode == "full":
        pairs = [
            (context, intervention)
            for context, intervention in CELL_KEYS
            for _ in range(sample_count // 4)
        ]
    elif mode == "diagonal":
        pairs = [
            (context, context)
            for context in (-1.0, 1.0)
            for _ in range(sample_count // 2)
        ]
    elif mode == "random":
        pairs = [
            (rng.choice((-1.0, 1.0)), rng.choice((-1.0, 1.0)))
            for _ in range(sample_count)
        ]
    else:
        raise ValueError("design mode must be 'full', 'diagonal', or 'random'")
    rng.shuffle(pairs)
    return pairs


def _make_stable_split(
    seed: int,
    sample_count: int,
    *,
    design_mode: str = "full",
) -> list[MechanismCase]:
    """Create y=c+epsilon with balanced marginal noise independent of x.

    Noise signs are balanced within each context stratum, so the context-only
    candidate has a deterministic discovery/held-out predictive advantage.
    Within each stratum, signs are randomly assigned to intervention cells.
    """
    rng = random.Random(seed)
    design = _make_design(seed + 5_000, sample_count, mode=design_mode)
    residual_by_index: dict[int, float] = {}
    for context in (-1.0, 1.0):
        indices = [
            index for index, (value, _) in enumerate(design)
            if value == context
        ]
        signs = (
            [-RESIDUAL_SCALE] * (len(indices) // 2)
            + [RESIDUAL_SCALE] * (len(indices) // 2)
        )
        rng.shuffle(signs)
        residual_by_index.update(zip(indices, signs))
    return [
        MechanismCase(
            context={"c": context},
            intervention={"x": intervention},
            outcome=context + residual_by_index[index],
        )
        for index, (context, intervention) in enumerate(design)
    ]


def _make_interaction_shift_split(
    seed: int,
    sample_count: int,
) -> list[MechanismCase]:
    """Use y=c+0.5*c*x: residual marginals stay balanced, conditionals change."""
    design = _make_design(seed + 5_000, sample_count, mode="full")
    return [
        MechanismCase(
            context={"c": context},
            intervention={"x": intervention},
            outcome=context + RESIDUAL_SCALE * context * intervention,
        )
        for context, intervention in design
    ]


def _residuals(cases: Sequence[MechanismCase]) -> list[float]:
    return [
        float(case.outcome) - float(case.context["c"])
        for case in cases
    ]


def _marginal_support_covered(
    reference: Sequence[MechanismCase],
    evaluation: Sequence[MechanismCase],
) -> bool:
    if not reference or not evaluation:
        raise ValueError("support splits must not be empty")
    reference_values = {
        "c": [float(case.context["c"]) for case in reference],
        "x": [float(case.intervention["x"]) for case in reference],
    }
    evaluation_values = {
        "c": [float(case.context["c"]) for case in evaluation],
        "x": [float(case.intervention["x"]) for case in evaluation],
    }
    return all(
        min(reference_values[name]) <= value <= max(reference_values[name])
        for name, values in evaluation_values.items()
        for value in values
    )


def _conditional_residual_score(cases: Sequence[MechanismCase]) -> float:
    """Maximum absolute mean residual across observed joint (c, x) cells."""
    if not cases:
        raise ValueError("cases must not be empty")
    groups: dict[tuple[float, float], list[float]] = {}
    for case, residual in zip(cases, _residuals(cases)):
        key = (float(case.context["c"]), float(case.intervention["x"]))
        groups.setdefault(key, []).append(residual)
    return max(abs(sum(values) / len(values)) for values in groups.values())


def _joint_input_total_variation(
    reference: Sequence[MechanismCase],
    evaluation: Sequence[MechanismCase],
) -> float:
    """Total variation distance between empirical 2x2 joint input frequencies."""
    if not reference or not evaluation:
        raise ValueError("joint input splits must not be empty")
    reference_counts = Counter(
        (float(case.context["c"]), float(case.intervention["x"]))
        for case in reference
    )
    evaluation_counts = Counter(
        (float(case.context["c"]), float(case.intervention["x"]))
        for case in evaluation
    )
    return 0.5 * sum(
        abs(
            reference_counts[key] / len(reference)
            - evaluation_counts[key] / len(evaluation)
        )
        for key in CELL_KEYS
    )


def _mse(cases: Sequence[MechanismCase], *, candidate: bool) -> float:
    if not cases:
        raise ValueError("cases must not be empty")
    errors = []
    for case in cases:
        prediction = float(case.context["c"]) if candidate else 0.0
        errors.append((prediction - float(case.outcome)) ** 2)
    return sum(errors) / len(errors)


def _summarize(
    condition: str,
    rows: Sequence[ConditionalMechanismTrial],
) -> ConditionalMechanismSummary:
    trials = len(rows)
    if trials == 0:
        raise ValueError("summary requires at least one trial")
    stable = condition == "stable_control"
    return ConditionalMechanismSummary(
        condition=condition,
        trials=trials,
        marginal_support_coverage_rate=(
            sum(row.marginal_support_covered for row in rows) / trials
        ),
        marginal_ks_alarm_rate=sum(row.marginal_ks_alarm for row in rows) / trials,
        conditional_residual_alarm_rate=(
            sum(row.conditional_residual_alarm for row in rows) / trials
        ),
        joint_input_alarm_rate=sum(row.joint_input_alarm for row in rows) / trials,
        legacy_guard_acceptance_rate=(
            sum(row.legacy_guard_acceptance for row in rows) / trials
        ),
        marginal_ks_guard_acceptance_rate=(
            sum(row.marginal_ks_guard_acceptance for row in rows) / trials
        ),
        combined_guard_acceptance_rate=(
            sum(row.combined_guard_acceptance for row in rows) / trials
        ),
        false_acceptance_rate=(
            sum(row.combined_guard_acceptance for row in rows) / trials
            if not stable else 0.0
        ),
        false_rejection_rate=(
            sum(not row.combined_guard_acceptance for row in rows) / trials
            if stable else 0.0
        ),
        mean_marginal_residual_ks_distance=(
            sum(row.marginal_residual_ks_distance for row in rows) / trials
        ),
        mean_conditional_residual_score=(
            sum(row.conditional_residual_score for row in rows) / trials
        ),
        mean_joint_input_total_variation=(
            sum(row.joint_input_total_variation for row in rows) / trials
        ),
        mean_held_out_gain=sum(row.held_out_gain for row in rows) / trials,
    )


def run_uagi_015_benchmark(
    seeds: Sequence[int] = tuple(range(20)),
    *,
    sample_count: int = 64,
    calibration_trials: int = 200,
    validation_trials: int = 200,
    target_false_alarm_rate: float = 0.05,
    minimum_held_out_gain: float = 0.10,
) -> UAGI015BenchmarkReport:
    """Compare marginal, conditional-residual, and joint-input diagnostics."""
    normalized_seeds = tuple(seeds)
    if not normalized_seeds or len(set(normalized_seeds)) != len(normalized_seeds):
        raise ValueError("seeds must be non-empty and unique")
    if any(not isinstance(seed, int) for seed in normalized_seeds):
        raise ValueError("seeds must be integers")
    if sample_count < 16 or sample_count % 4 != 0:
        raise ValueError("sample_count must be a multiple of 4 and at least 16")
    if calibration_trials < 20 or validation_trials < 20:
        raise ValueError("calibration_trials and validation_trials must be at least 20")
    minimum_gain = float(minimum_held_out_gain)
    if not math.isfinite(minimum_gain) or minimum_gain < 0.0:
        raise ValueError("minimum_held_out_gain must be finite and non-negative")
    target = float(target_false_alarm_rate)
    if not math.isfinite(target) or not 0.0 <= target <= 1.0:
        raise ValueError("target_false_alarm_rate must be in [0, 1]")

    grid = [index / 1_000.0 for index in range(1_001)]

    marginal_ks_cal_scores = []
    marginal_ks_val_scores = []
    conditional_cal_scores = []
    conditional_val_scores = []
    joint_cal_scores = []
    joint_val_scores = []
    for index in range(calibration_trials):
        left = _make_stable_split(101_000_000 + index * 2, sample_count)
        right = _make_stable_split(101_000_001 + index * 2, sample_count)
        marginal_ks_cal_scores.append(
            two_sample_ks_distance(_residuals(left), _residuals(right))
        )
        conditional_cal_scores.append(_conditional_residual_score(right))
        random_left = _make_design(303_000_000 + index * 2, sample_count, mode="random")
        random_right = _make_design(303_000_001 + index * 2, sample_count, mode="random")
        joint_cal_scores.append(
            _joint_input_total_variation(
                [
                    MechanismCase({"c": c}, {"x": x}, 0.0)
                    for c, x in random_left
                ],
                [
                    MechanismCase({"c": c}, {"x": x}, 0.0)
                    for c, x in random_right
                ],
            )
        )

    for index in range(validation_trials):
        left = _make_stable_split(202_000_000 + index * 2, sample_count)
        right = _make_stable_split(202_000_001 + index * 2, sample_count)
        marginal_ks_val_scores.append(
            two_sample_ks_distance(_residuals(left), _residuals(right))
        )
        conditional_val_scores.append(_conditional_residual_score(right))
        random_left = _make_design(404_000_000 + index * 2, sample_count, mode="random")
        random_right = _make_design(404_000_001 + index * 2, sample_count, mode="random")
        joint_val_scores.append(
            _joint_input_total_variation(
                [
                    MechanismCase({"c": c}, {"x": x}, 0.0)
                    for c, x in random_left
                ],
                [
                    MechanismCase({"c": c}, {"x": x}, 0.0)
                    for c, x in random_right
                ],
            )
        )

    marginal_ks_calibration = _calibrate_score_threshold(
        "marginal_residual_ks",
        marginal_ks_cal_scores,
        grid,
        target_false_alarm_rate=target,
    )
    marginal_ks_validation = _validate_score_threshold(
        "marginal_residual_ks",
        marginal_ks_val_scores,
        marginal_ks_calibration.selected_threshold,
    )
    conditional_calibration = _calibrate_score_threshold(
        "conditional_joint_cell_residual_mean",
        conditional_cal_scores,
        grid,
        target_false_alarm_rate=target,
    )
    conditional_validation = _validate_score_threshold(
        "conditional_joint_cell_residual_mean",
        conditional_val_scores,
        conditional_calibration.selected_threshold,
    )
    joint_input_calibration = _calibrate_score_threshold(
        "joint_input_total_variation",
        joint_cal_scores,
        grid,
        target_false_alarm_rate=target,
    )
    joint_input_validation = _validate_score_threshold(
        "joint_input_total_variation",
        joint_val_scores,
        joint_input_calibration.selected_threshold,
    )

    rows: list[ConditionalMechanismTrial] = []
    for seed_index, seed in enumerate(normalized_seeds):
        trial_seed = 505_000_000 + seed * 10_007
        discovery = _make_stable_split(trial_seed + 11, sample_count)
        reference = _make_stable_split(trial_seed + 12, sample_count)
        if seed_index % len(CONDITIONS) == 0:
            condition = "stable_control"
            evaluation = _make_stable_split(trial_seed + 13, sample_count)
        elif seed_index % len(CONDITIONS) == 1:
            condition = "conditional_interaction_shift"
            evaluation = _make_interaction_shift_split(
                trial_seed + 13, sample_count
            )
        else:
            condition = "joint_distribution_shift"
            evaluation = _make_stable_split(
                trial_seed + 13,
                sample_count,
                design_mode="diagonal",
            )

        baseline_discovery = _mse(discovery, candidate=False)
        candidate_discovery = _mse(discovery, candidate=True)
        baseline_held = _mse(evaluation, candidate=False)
        candidate_held = _mse(evaluation, candidate=True)
        held_gain = baseline_held - candidate_held
        admitted = candidate_discovery < baseline_discovery - 1e-12
        marginal_support_covered = _marginal_support_covered(
            discovery, evaluation
        )
        marginal_ks = two_sample_ks_distance(
            _residuals(reference), _residuals(evaluation)
        )
        conditional_score = _conditional_residual_score(evaluation)
        joint_tv = _joint_input_total_variation(reference, evaluation)
        marginal_ks_alarm = (
            marginal_ks > marginal_ks_calibration.selected_threshold
        )
        conditional_alarm = (
            conditional_score > conditional_calibration.selected_threshold
        )
        joint_alarm = (
            joint_tv > joint_input_calibration.selected_threshold
        )
        legacy_accept = (
            admitted and marginal_support_covered and held_gain >= minimum_gain
        )
        marginal_ks_accept = legacy_accept and not marginal_ks_alarm
        combined_accept = (
            legacy_accept and not conditional_alarm and not joint_alarm
        )
        rows.append(
            ConditionalMechanismTrial(
                seed=seed,
                condition=condition,
                marginal_support_covered=marginal_support_covered,
                marginal_residual_ks_distance=marginal_ks,
                conditional_residual_score=conditional_score,
                joint_input_total_variation=joint_tv,
                marginal_ks_alarm=marginal_ks_alarm,
                conditional_residual_alarm=conditional_alarm,
                joint_input_alarm=joint_alarm,
                discovery_admission=admitted,
                baseline_held_out_mse=baseline_held,
                candidate_held_out_mse=candidate_held,
                held_out_gain=held_gain,
                legacy_guard_acceptance=legacy_accept,
                marginal_ks_guard_acceptance=marginal_ks_accept,
                combined_guard_acceptance=combined_accept,
            )
        )

    summaries = tuple(
        _summarize(
            condition,
            [row for row in rows if row.condition == condition],
        )
        for condition in CONDITIONS
    )
    return UAGI015BenchmarkReport(
        seeds=normalized_seeds,
        sample_count=sample_count,
        minimum_held_out_gain=minimum_gain,
        target_false_alarm_rate=target,
        marginal_ks_calibration=marginal_ks_calibration,
        marginal_ks_validation=marginal_ks_validation,
        conditional_calibration=conditional_calibration,
        conditional_validation=conditional_validation,
        joint_input_calibration=joint_input_calibration,
        joint_input_validation=joint_input_validation,
        rows=tuple(rows),
        summaries=summaries,
    )
