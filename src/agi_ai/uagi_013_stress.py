"""Noise, contamination, and hypothesis-misspecification stress tests.

This benchmark asks when finite-grammar residual search should abstain rather
than force a candidate. It is synthetic and does not establish causal discovery.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from agi_ai.candidate_search_benchmark import (
    FEATURE_GRAMMAR,
    _explained_residual_energy,
)
from agi_ai.mechanism_discovery import Mechanism, MechanismCase

STRATEGIES = ("failure_guided", "random", "fixed_pool")
FIXED_POOL_NAMES = {"context:c", "intervention:x"}


@dataclass(frozen=True)
class StressCondition:
    name: str
    noise_sd: float
    outlier_rate: float
    omitted_truth: bool


CONDITIONS = (
    StressCondition("noisy_in_grammar", 0.35, 0.0, False),
    StressCondition("contaminated_in_grammar", 0.15, 0.10, False),
    StressCondition("omitted_x5_extrapolation", 0.05, 0.0, True),
)


@dataclass(frozen=True)
class StressTrial:
    seed: int
    condition: str
    strategy: str
    candidate_budget: int
    selected_terms: tuple[str, ...]
    target_in_grammar: bool
    recovered_target: bool
    discovery_admission: bool
    held_out_gain: float
    support_covered: bool
    accepted_by_guard: bool
    false_acceptance: bool


@dataclass(frozen=True)
class StressSummary:
    condition: str
    strategy: str
    trials: int
    target_recall_rate: float
    discovery_admission_rate: float
    held_out_positive_gain_rate: float
    guarded_acceptance_rate: float
    support_rejection_rate: float
    false_acceptance_rate: float


@dataclass(frozen=True)
class StressBenchmarkReport:
    seeds: tuple[int, ...]
    candidate_budget: int
    minimum_held_out_gain: float
    rows: tuple[StressTrial, ...]
    summaries: tuple[StressSummary, ...]


def _term_value(name: str, case: MechanismCase) -> float:
    c = float(case.context["c"])
    x = float(case.intervention["x"])
    return {
        "context:c": c,
        "intervention:x": x,
        "context:c*intervention:x": c * x,
        "intervention:x^2": x * x,
    }.get(name, x**5)


def _make_split(
    rng: random.Random,
    *,
    condition: StressCondition,
    count: int,
    held_out: bool,
) -> list[MechanismCase]:
    cases = []
    for _ in range(count):
        c = rng.uniform(-1.0, 1.0)
        if held_out and condition.omitted_truth:
            x = rng.choice((-1.0, 1.0)) * rng.uniform(1.25, 1.9)
        else:
            x = rng.uniform(-1.0, 1.0)
        if condition.omitted_truth:
            signal = 1.4 * x**5
        else:
            signal = 1.4 * (c * x if condition.name == "noisy_in_grammar" else x * x)
        noise = rng.gauss(0.0, condition.noise_sd)
        if rng.random() < condition.outlier_rate:
            noise += rng.choice((-1.0, 1.0)) * 5.0
        cases.append(MechanismCase({"c": c}, {"x": x}, signal + noise))
    return cases


def _score(
    model: Mechanism,
    cases: Sequence[MechanismCase],
    *,
    robust: bool = False,
) -> float:
    errors = []
    for case in cases:
        prediction = float(model.predict(case.context, case.intervention))
        if not math.isfinite(prediction):
            raise ValueError("predictions must be finite")
        residual = prediction - float(case.outcome)
        errors.append(abs(residual) if robust else residual * residual)
    return sum(errors) / len(errors)


def _fit(
    term_name: str,
    cases: Sequence[MechanismCase],
    *,
    robust: bool,
) -> tuple[Mechanism, float]:
    values = [_term_value(term_name, case) for case in cases]
    residuals = [float(case.outcome) for case in cases]
    if robust:
        # Huber-like iteratively reweighted one-dimensional fit. Fixed 5 steps
        # and a declared cutoff make the fitting budget deterministic.
        alpha = 0.0
        for _ in range(5):
            errors = [y - alpha * x for x, y in zip(values, residuals)]
            weights = [1.0 if abs(error) <= 1.0 else 1.0 / abs(error) for error in errors]
            denominator = sum(w * x * x for w, x in zip(weights, values))
            numerator = sum(w * x * y for w, x, y in zip(weights, values, residuals))
            alpha = numerator / denominator if denominator > 1e-15 else 0.0
    else:
        denominator = sum(x * x for x in values)
        numerator = sum(x * y for x, y in zip(values, residuals))
        alpha = numerator / denominator if denominator > 1e-15 else 0.0

    def predict(context, intervention, *, _alpha=alpha, _name=term_name):
        case = MechanismCase(context, intervention, 0.0)
        return _alpha * _term_value(_name, case)

    model = Mechanism(f"stress[{term_name}]", predict)
    return model, _score(model, cases, robust=robust)


def run_stress_benchmark(
    seeds: Sequence[int] = tuple(range(20)),
    *,
    candidate_budget: int = 2,
    minimum_held_out_gain: float = 0.25,
) -> StressBenchmarkReport:
    """Compare bounded search and a conservative held-out abstention guard."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be integers")
    if candidate_budget < 1 or candidate_budget > 2:
        raise ValueError("candidate_budget must be 1 or 2")
    if not math.isfinite(minimum_held_out_gain) or minimum_held_out_gain < 0:
        raise ValueError("minimum_held_out_gain must be finite and non-negative")

    rows: list[StressTrial] = []
    baseline = Mechanism("zero", lambda context, intervention: 0.0)
    for seed in seeds:
        for condition_index, condition in enumerate(CONDITIONS):
            task_seed = seed * 1_000_033 + condition_index * 7_919 + 73
            rng = random.Random(task_seed)
            discovery = _make_split(rng, condition=condition, count=48, held_out=False)
            held_out = _make_split(rng, condition=condition, count=48, held_out=True)
            robust_fit = condition.outlier_rate > 0
            baseline_discovery = _score(baseline, discovery, robust=robust_fit)
            baseline_held = _score(baseline, held_out, robust=robust_fit)
            guided = sorted(
                FEATURE_GRAMMAR,
                key=lambda term: _explained_residual_energy(term, discovery),
                reverse=True,
            )[:candidate_budget]
            random_terms = random.Random(task_seed ^ 0xC0FFEE).sample(
                list(FEATURE_GRAMMAR), candidate_budget
            )
            fixed = [term for term in FEATURE_GRAMMAR if term.name in FIXED_POOL_NAMES][
                :candidate_budget
            ]
            for strategy, terms in (
                ("failure_guided", guided),
                ("random", random_terms),
                ("fixed_pool", fixed),
            ):
                fitted = [_fit(term.name, discovery, robust=robust_fit) for term in terms]
                selected, discovery_score = min(fitted, key=lambda item: item[1])
                held_score = _score(selected, held_out, robust=robust_fit)
                gain = baseline_held - held_score
                admitted = discovery_score < baseline_discovery - 1e-12
                observed_min = min(float(case.intervention["x"]) for case in discovery)
                observed_max = max(float(case.intervention["x"]) for case in discovery)
                support_margin = 0.1 * (observed_max - observed_min)
                support_covered = all(
                    observed_min - support_margin
                    <= float(case.intervention["x"])
                    <= observed_max + support_margin
                    for case in held_out
                )
                accepted = (
                    admitted
                    and support_covered
                    and gain >= minimum_held_out_gain
                )
                target_name = (
                    "context:c*intervention:x"
                    if condition.name == "noisy_in_grammar"
                    else "intervention:x^2"
                    if condition.name == "contaminated_in_grammar"
                    else "x^5"
                )
                target_present = not condition.omitted_truth
                recovered = target_present and target_name in {term.name for term in terms}
                rows.append(
                    StressTrial(
                        seed, condition.name, strategy, candidate_budget,
                        tuple(term.name for term in terms), target_present,
                        recovered, admitted, gain, support_covered, accepted,
                        accepted and condition.omitted_truth,
                    )
                )

    summaries = []
    for condition in CONDITIONS:
        for strategy in STRATEGIES:
            subset = [
                row for row in rows
                if row.condition == condition.name and row.strategy == strategy
            ]
            count = len(subset)
            admissions = sum(row.discovery_admission for row in subset)
            accepted = sum(row.accepted_by_guard for row in subset)
            summaries.append(
                StressSummary(
                    condition.name,
                    strategy,
                    count,
                    sum(row.recovered_target for row in subset) / count,
                    admissions / count,
                    sum(row.held_out_gain > 0 for row in subset) / count,
                    accepted / count,
                    sum(not row.support_covered for row in subset) / count,
                    (
                        sum(row.false_acceptance for row in subset) / accepted
                        if accepted else 0.0
                    ),
                )
            )
    return StressBenchmarkReport(
        seeds, candidate_budget, minimum_held_out_gain,
        tuple(rows), tuple(summaries)
    )
