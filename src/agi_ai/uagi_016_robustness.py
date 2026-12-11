"""Nuisance-matched and family-wise calibration for change diagnostics."""
from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from agi_ai.mechanism_discovery import MechanismCase
from agi_ai.uagi_014_mechanism_shift import two_sample_ks_distance

NOISE_MODES = ("iid", "heteroscedastic", "dependent")
SHIFT_CONDITIONS = (
    "latent_confounder_composition_shift",
    "mechanism_interaction_shift",
    "joint_covariate_shift",
)
CELL_KEYS = ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0))
METRICS = ("marginal_ks", "conditional_residual", "joint_input_tv")


@dataclass(frozen=True)
class ScoreVector:
    marginal_ks: float
    conditional_residual: float
    joint_input_tv: float


@dataclass(frozen=True)
class ThresholdResult:
    metric: str
    threshold: float
    calibration_false_alarm_rate: float
    target_false_alarm_rate: float
    target_met: bool
    trials: int


@dataclass(frozen=True)
class NullRegimeReport:
    noise_mode: str
    marginal_ks: ThresholdResult
    conditional_residual: ThresholdResult
    joint_input_tv: ThresholdResult
    familywise_max: ThresholdResult
    calibration_naive_union_rate: float
    calibration_familywise_rate: float
    validation_marginal_ks_rate: float
    validation_conditional_residual_rate: float
    validation_joint_input_tv_rate: float
    validation_naive_union_rate: float
    validation_familywise_rate: float
    validation_trials: int


@dataclass(frozen=True)
class GuardTrial:
    seed: int
    condition: str
    calibration_noise_mode: str
    scores: ScoreVector
    marginal_alarm: bool
    conditional_alarm: bool
    joint_input_alarm: bool
    naive_union_alarm: bool
    familywise_alarm: bool


@dataclass(frozen=True)
class GuardSummary:
    condition: str
    trials: int
    marginal_alarm_rate: float
    conditional_alarm_rate: float
    joint_input_alarm_rate: float
    naive_union_alarm_rate: float
    familywise_alarm_rate: float
    mean_marginal_ks: float
    mean_conditional_residual: float
    mean_joint_input_tv: float


@dataclass(frozen=True)
class UAGI016BenchmarkReport:
    seeds: tuple[int, ...]
    sample_count: int
    target_false_alarm_rate: float
    calibration_trials: int
    validation_trials: int
    null_regimes: tuple[NullRegimeReport, ...]
    rows: tuple[GuardTrial, ...]
    summaries: tuple[GuardSummary, ...]


def _validate_scores(scores: Sequence[float], label: str) -> list[float]:
    if not scores:
        raise ValueError(f"{label} must not be empty")
    values = [float(score) for score in scores]
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"{label} must contain finite values in [0, 1]")
    return values


def _calibrate_threshold(
    metric: str,
    scores: Sequence[float],
    *,
    target_false_alarm_rate: float,
) -> ThresholdResult:
    values = _validate_scores(scores, "calibration scores")
    target = float(target_false_alarm_rate)
    if not math.isfinite(target) or not 0.0 <= target <= 1.0:
        raise ValueError("target_false_alarm_rate must be in [0, 1]")
    grid = sorted(set(values))
    eligible = [
        threshold for threshold in grid
        if sum(value > threshold for value in values) / len(values) <= target
    ]
    selected = eligible[0] if eligible else max(values)
    rate = sum(value > selected for value in values) / len(values)
    return ThresholdResult(
        metric=metric,
        threshold=selected,
        calibration_false_alarm_rate=rate,
        target_false_alarm_rate=target,
        target_met=rate <= target,
        trials=len(values),
    )


def _standardized_max(
    scores: ScoreVector,
    thresholds: dict[str, ThresholdResult],
) -> float:
    return max(
        getattr(scores, metric) / max(thresholds[metric].threshold, 1e-6)
        for metric in METRICS
    )


def _familywise_value(
    scores: ScoreVector,
    thresholds: dict[str, ThresholdResult],
) -> float:
    value = _standardized_max(scores, thresholds)
    return value / (1.0 + value)


def _calibrate_familywise(
    scores: Sequence[ScoreVector],
    thresholds: dict[str, ThresholdResult],
    target: float,
) -> ThresholdResult:
    if not scores:
        raise ValueError("family-wise calibration requires score vectors")
    values = [_familywise_value(item, thresholds) for item in scores]
    return _calibrate_threshold(
        "familywise_standardized_max", values,
        target_false_alarm_rate=target,
    )


def _familywise_alarm(
    scores: ScoreVector,
    thresholds: dict[str, ThresholdResult],
    familywise_threshold: ThresholdResult,
) -> bool:
    return _familywise_value(scores, thresholds) > familywise_threshold.threshold


def _make_noise_cases(seed: int, count: int, mode: str) -> list[MechanismCase]:
    rng = random.Random(seed)
    if mode not in NOISE_MODES:
        raise ValueError(f"noise_mode must be one of {NOISE_MODES}")
    design = [
        (rng.choice((-1.0, 1.0)), rng.choice((-1.0, 1.0)))
        for _ in range(count)
    ]
    noises: list[float] = []
    previous = 0.0
    for _ in range(count):
        if mode == "dependent":
            previous = 0.65 * previous + math.sqrt(1.0 - 0.65**2) * rng.gauss(0.0, 0.5)
            noise = previous
        else:
            noise = rng.gauss(0.0, 0.5)
        noises.append(noise)
    cases = []
    for (context, intervention), noise in zip(design, noises):
        scale = (
            0.35 if context * intervention > 0.0 else 1.0
        ) if mode == "heteroscedastic" else 1.0
        cases.append(
            MechanismCase(
                {"c": context}, {"x": intervention}, context + scale * noise
            )
        )
    return cases


def _balanced_factorial(seed: int, count: int, mode: str) -> list[MechanismCase]:
    rng = random.Random(seed)
    per_cell = count // 4
    cases: list[MechanismCase] = []
    for context, intervention in CELL_KEYS:
        if mode == "balanced":
            residuals = [-0.5] * (per_cell // 2) + [0.5] * (per_cell // 2)
            rng.shuffle(residuals)
        elif mode == "confounder":
            # y=c+0.5*z is fixed; only the latent z|x composition changes.
            residuals = [0.5 * intervention] * per_cell
        elif mode == "interaction":
            residuals = [0.5 * context * intervention] * per_cell
        else:
            raise ValueError("unknown residual mode")
        cases.extend(
            MechanismCase({"c": context}, {"x": intervention}, context + residual)
            for residual in residuals
        )
    rng.shuffle(cases)
    return cases


def _diagonal_factorial(seed: int, count: int) -> list[MechanismCase]:
    rng = random.Random(seed)
    cases: list[MechanismCase] = []
    per_context = count // 2
    for value in (-1.0, 1.0):
        residuals = [-0.5] * (per_context // 2) + [0.5] * (per_context // 2)
        rng.shuffle(residuals)
        cases.extend(
            MechanismCase({"c": value}, {"x": value}, value + residual)
            for residual in residuals
        )
    rng.shuffle(cases)
    return cases


def _residuals(cases: Sequence[MechanismCase]) -> list[float]:
    return [
        float(case.outcome) - float(case.context["c"])
        for case in cases
    ]


def _cell_means(cases: Sequence[MechanismCase]) -> dict[tuple[float, float], float]:
    grouped: dict[tuple[float, float], list[float]] = {}
    for case, residual in zip(cases, _residuals(cases)):
        key = (float(case.context["c"]), float(case.intervention["x"]))
        grouped.setdefault(key, []).append(residual)
    return {key: sum(values) / len(values) for key, values in grouped.items()}


def _joint_tv(
    reference: Sequence[MechanismCase],
    evaluation: Sequence[MechanismCase],
) -> float:
    left = Counter(
        (float(case.context["c"]), float(case.intervention["x"]))
        for case in reference
    )
    right = Counter(
        (float(case.context["c"]), float(case.intervention["x"]))
        for case in evaluation
    )
    return 0.5 * sum(
        abs(left[key] / len(reference) - right[key] / len(evaluation))
        for key in CELL_KEYS
    )


def score_pair(
    reference: Sequence[MechanismCase],
    evaluation: Sequence[MechanismCase],
) -> ScoreVector:
    """Score pooled residual, shared-cell conditional residual, and joint inputs."""
    if not reference or not evaluation:
        raise ValueError("reference and evaluation splits must not be empty")
    left_means = _cell_means(reference)
    right_means = _cell_means(evaluation)
    shared = left_means.keys() & right_means.keys()
    difference = max(
        (abs(right_means[cell] - left_means[cell]) for cell in shared),
        default=0.0,
    )
    conditional = difference / (1.0 + difference)
    result = ScoreVector(
        marginal_ks=two_sample_ks_distance(_residuals(reference), _residuals(evaluation)),
        conditional_residual=conditional,
        joint_input_tv=_joint_tv(reference, evaluation),
    )
    _validate_scores(
        [result.marginal_ks, result.conditional_residual, result.joint_input_tv],
        "diagnostic scores",
    )
    return result


def _make_null_score_vectors(
    seed_offset: int,
    trials: int,
    count: int,
    mode: str,
) -> list[ScoreVector]:
    return [
        score_pair(
            _make_noise_cases(seed_offset + index * 17, count, mode),
            _make_noise_cases(seed_offset + index * 17 + 1_000_003, count, mode),
        )
        for index in range(trials)
    ]


def _metric_thresholds(
    vectors: Sequence[ScoreVector], target: float
) -> dict[str, ThresholdResult]:
    return {
        metric: _calibrate_threshold(
            metric, [getattr(vector, metric) for vector in vectors],
            target_false_alarm_rate=target,
        )
        for metric in METRICS
    }


def _alarm_rates(
    vectors: Sequence[ScoreVector],
    thresholds: dict[str, ThresholdResult],
    family: ThresholdResult,
) -> tuple[float, float, float, float, float]:
    rates = tuple(
        sum(getattr(vector, metric) > thresholds[metric].threshold for vector in vectors)
        / len(vectors)
        for metric in METRICS
    )
    union = sum(
        any(getattr(vector, metric) > thresholds[metric].threshold for metric in METRICS)
        for vector in vectors
    ) / len(vectors)
    family_rate = sum(_familywise_alarm(vector, thresholds, family) for vector in vectors) / len(vectors)
    return (*rates, union, family_rate)


def _regime_report(
    mode: str,
    calibration: Sequence[ScoreVector],
    validation: Sequence[ScoreVector],
    target: float,
) -> tuple[NullRegimeReport, dict[str, ThresholdResult], ThresholdResult]:
    thresholds = _metric_thresholds(calibration, target)
    family = _calibrate_familywise(calibration, thresholds, target)
    calibration_rates = _alarm_rates(calibration, thresholds, family)
    validation_rates = _alarm_rates(validation, thresholds, family)
    report = NullRegimeReport(
        noise_mode=mode,
        marginal_ks=thresholds["marginal_ks"],
        conditional_residual=thresholds["conditional_residual"],
        joint_input_tv=thresholds["joint_input_tv"],
        familywise_max=family,
        calibration_naive_union_rate=calibration_rates[3],
        calibration_familywise_rate=calibration_rates[4],
        validation_marginal_ks_rate=validation_rates[0],
        validation_conditional_residual_rate=validation_rates[1],
        validation_joint_input_tv_rate=validation_rates[2],
        validation_naive_union_rate=validation_rates[3],
        validation_familywise_rate=validation_rates[4],
        validation_trials=len(validation),
    )
    return report, thresholds, family


def _summarize(condition: str, rows: Sequence[GuardTrial]) -> GuardSummary:
    if not rows:
        raise ValueError("summary requires at least one trial")
    count = len(rows)
    return GuardSummary(
        condition=condition,
        trials=count,
        marginal_alarm_rate=sum(row.marginal_alarm for row in rows) / count,
        conditional_alarm_rate=sum(row.conditional_alarm for row in rows) / count,
        joint_input_alarm_rate=sum(row.joint_input_alarm for row in rows) / count,
        naive_union_alarm_rate=sum(row.naive_union_alarm for row in rows) / count,
        familywise_alarm_rate=sum(row.familywise_alarm for row in rows) / count,
        mean_marginal_ks=sum(row.scores.marginal_ks for row in rows) / count,
        mean_conditional_residual=sum(row.scores.conditional_residual for row in rows) / count,
        mean_joint_input_tv=sum(row.scores.joint_input_tv for row in rows) / count,
    )


def run_uagi_016_benchmark(
    seeds: Sequence[int] = tuple(range(20)),
    *,
    sample_count: int = 64,
    calibration_trials: int = 200,
    validation_trials: int = 200,
    target_false_alarm_rate: float = 0.05,
) -> UAGI016BenchmarkReport:
    """Calibrate each detector and their union under nuisance-matched nulls."""
    normalized = tuple(seeds)
    if not normalized or len(set(normalized)) != len(normalized):
        raise ValueError("seeds must be non-empty and unique")
    if any(not isinstance(seed, int) for seed in normalized):
        raise ValueError("seeds must be integers")
    if sample_count < 32 or sample_count % 4 != 0:
        raise ValueError("sample_count must be a multiple of 4 and at least 32")
    if calibration_trials < 20 or validation_trials < 20:
        raise ValueError("calibration_trials and validation_trials must be at least 20")
    target = float(target_false_alarm_rate)
    if not math.isfinite(target) or not 0.0 <= target <= 1.0:
        raise ValueError("target_false_alarm_rate must be in [0, 1]")

    regime_reports: list[NullRegimeReport] = []
    thresholds_by_mode: dict[str, dict[str, ThresholdResult]] = {}
    family_by_mode: dict[str, ThresholdResult] = {}
    for mode_index, mode in enumerate(NOISE_MODES):
        calibration = _make_null_score_vectors(
            610_000_000 + mode_index * 10_000_000,
            calibration_trials, sample_count, mode,
        )
        validation = _make_null_score_vectors(
            710_000_000 + mode_index * 10_000_000,
            validation_trials, sample_count, mode,
        )
        regime, thresholds, family = _regime_report(
            mode, calibration, validation, target
        )
        regime_reports.append(regime)
        thresholds_by_mode[mode] = thresholds
        family_by_mode[mode] = family

    rows: list[GuardTrial] = []

    def record(
        seed: int,
        condition: str,
        mode: str,
        reference: Sequence[MechanismCase],
        evaluation: Sequence[MechanismCase],
    ) -> None:
        scores = score_pair(reference, evaluation)
        thresholds = thresholds_by_mode[mode]
        family = family_by_mode[mode]
        marginal_alarm = scores.marginal_ks > thresholds["marginal_ks"].threshold
        conditional_alarm = (
            scores.conditional_residual > thresholds["conditional_residual"].threshold
        )
        joint_alarm = scores.joint_input_tv > thresholds["joint_input_tv"].threshold
        union_alarm = marginal_alarm or conditional_alarm or joint_alarm
        rows.append(
            GuardTrial(
                seed=seed,
                condition=condition,
                calibration_noise_mode=mode,
                scores=scores,
                marginal_alarm=marginal_alarm,
                conditional_alarm=conditional_alarm,
                joint_input_alarm=joint_alarm,
                naive_union_alarm=union_alarm,
                familywise_alarm=_familywise_alarm(scores, thresholds, family),
            )
        )

    for seed in normalized:
        for mode_index, mode in enumerate(NOISE_MODES):
            base = 810_000_000 + seed * 100_003 + mode_index * 997
            record(
                seed, f"stable_{mode}_null", mode,
                _make_noise_cases(base, sample_count, mode),
                _make_noise_cases(base + 1, sample_count, mode),
            )

        base = 910_000_000 + seed * 10_007
        reference = _balanced_factorial(base, sample_count, "balanced")
        confounded = _balanced_factorial(base + 1, sample_count, "confounder")
        interaction = _balanced_factorial(base + 2, sample_count, "interaction")
        record(seed, "latent_confounder_composition_shift", "iid", reference, confounded)
        record(seed, "mechanism_interaction_shift", "iid", reference, interaction)
        record(
            seed, "joint_covariate_shift", "iid", reference,
            _diagonal_factorial(base + 3, sample_count),
        )

    conditions = (
        *(f"stable_{mode}_null" for mode in NOISE_MODES),
        *SHIFT_CONDITIONS,
    )
    summaries = tuple(
        _summarize(
            condition, [row for row in rows if row.condition == condition]
        )
        for condition in conditions
    )
    return UAGI016BenchmarkReport(
        seeds=normalized,
        sample_count=sample_count,
        target_false_alarm_rate=target,
        calibration_trials=calibration_trials,
        validation_trials=validation_trials,
        null_regimes=tuple(regime_reports),
        rows=tuple(rows),
        summaries=summaries,
    )
