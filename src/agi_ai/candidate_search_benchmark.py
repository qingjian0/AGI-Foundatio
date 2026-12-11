"""Controlled comparison of residual-guided, random, and fixed candidate search.

The benchmark is synthetic and intentionally bounded. It measures search
behavior on a declared finite feature grammar; it does not establish causal
discovery in open environments.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from agi_ai.failure_guided_generation import FeatureTerm
from agi_ai.mechanism_discovery import Mechanism, MechanismCase

FEATURE_GRAMMAR = (
    FeatureTerm("context", "c"),
    FeatureTerm("intervention", "x"),
    FeatureTerm("interaction", "c", "x"),
    FeatureTerm("square", "x"),
)
FIXED_HYPOTHESIS_POOL = FEATURE_GRAMMAR[:2]
STRATEGIES = ("failure_guided", "random", "fixed_pool")


@dataclass(frozen=True)
class CandidateTrial:
    seed: int
    target_term: str
    strategy: str
    selected_terms: tuple[str, ...]
    candidate_budget: int
    feature_terms_scanned: int
    candidate_models_scored: int
    baseline_discovery_mse: float
    selected_discovery_mse: float
    baseline_held_out_mse: float
    selected_held_out_mse: float
    recovered_target: bool
    discovery_admission: bool
    false_admission: bool

    @property
    def held_out_gain(self) -> float:
        return self.baseline_held_out_mse - self.selected_held_out_mse


@dataclass(frozen=True)
class StrategySummary:
    strategy: str
    trials: int
    target_recall_rate: float
    discovery_admission_rate: float
    false_admission_rate: float
    positive_held_out_gain_rate: float
    mean_held_out_gain: float
    mean_feature_terms_scanned: float
    mean_candidate_models_scored: float


@dataclass(frozen=True)
class CandidateBenchmarkReport:
    seeds: tuple[int, ...]
    candidate_budget: int
    rows: tuple[CandidateTrial, ...]
    summaries: tuple[StrategySummary, ...]


def _feature_value(term: FeatureTerm, case: MechanismCase) -> float:
    return term.evaluate(case)


def _mse(predictor: Mechanism, cases: Sequence[MechanismCase]) -> float:
    if not cases:
        raise ValueError("benchmark split must not be empty")
    errors = []
    for case in cases:
        prediction = float(predictor.predict(case.context, case.intervention))
        if not math.isfinite(prediction):
            raise ValueError("candidate predictions must be finite")
        errors.append((prediction - float(case.outcome)) ** 2)
    return sum(errors) / len(errors)


def _make_cases(
    rng: random.Random,
    term: FeatureTerm,
    count: int,
    *,
    held_out: bool,
) -> list[MechanismCase]:
    cases = []
    for _ in range(count):
        if held_out:
            context_value = rng.choice((-1.0, 1.0)) * rng.uniform(1.2, 2.0)
            intervention_value = rng.choice((-1.0, 1.0)) * rng.uniform(1.2, 2.0)
        else:
            context_value = rng.uniform(-1.0, 1.0)
            intervention_value = rng.uniform(-1.0, 1.0)
        case = MechanismCase(
            {"c": context_value},
            {"x": intervention_value},
            0.0,
        )
        outcome = 1.5 * _feature_value(term, case)
        cases.append(
            MechanismCase(case.context, case.intervention, outcome)
        )
    return cases


def _explained_residual_energy(
    term: FeatureTerm,
    discovery_cases: Sequence[MechanismCase],
) -> float:
    values = [_feature_value(term, case) for case in discovery_cases]
    residuals = [float(case.outcome) for case in discovery_cases]
    denominator = sum(value * value for value in values)
    if denominator <= 1e-15:
        return 0.0
    numerator = sum(value * residual for value, residual in zip(values, residuals))
    return numerator * numerator / denominator


def _fit_term(
    term: FeatureTerm,
    discovery_cases: Sequence[MechanismCase],
) -> tuple[Mechanism, float]:
    values = [_feature_value(term, case) for case in discovery_cases]
    residuals = [float(case.outcome) for case in discovery_cases]
    denominator = sum(value * value for value in values)
    numerator = sum(value * residual for value, residual in zip(values, residuals))
    coefficient = numerator / denominator if denominator > 1e-15 else 0.0

    def predict(context, intervention, *, _term=term, _coefficient=coefficient):
        case = MechanismCase(context, intervention, 0.0)
        return _coefficient * _feature_value(_term, case)

    candidate = Mechanism(f"candidate[{term.name}]", predict)
    return candidate, _mse(candidate, discovery_cases)


def _summarize(
    strategy: str,
    rows: Sequence[CandidateTrial],
) -> StrategySummary:
    trials = len(rows)
    admissions = sum(row.discovery_admission for row in rows)
    return StrategySummary(
        strategy=strategy,
        trials=trials,
        target_recall_rate=sum(row.recovered_target for row in rows) / trials,
        discovery_admission_rate=admissions / trials,
        false_admission_rate=(
            sum(row.false_admission for row in rows) / admissions
            if admissions else 0.0
        ),
        positive_held_out_gain_rate=(
            sum(row.held_out_gain > 1e-12 for row in rows) / trials
        ),
        mean_held_out_gain=sum(row.held_out_gain for row in rows) / trials,
        mean_feature_terms_scanned=(
            sum(row.feature_terms_scanned for row in rows) / trials
        ),
        mean_candidate_models_scored=(
            sum(row.candidate_models_scored for row in rows) / trials
        ),
    )


def run_candidate_search_benchmark(
    seeds: Sequence[int] = tuple(range(20)),
    *,
    candidate_budget: int = 2,
) -> CandidateBenchmarkReport:
    """Compare strategies on four hidden mechanisms with disjoint test ranges.

    All strategies receive the same number of candidate-model evaluations.
    Failure-guided search inspects the declared grammar to rank residual
    corrections; random search samples terms; fixed_pool uses two predeclared
    main-effect hypotheses. Held-out data never influences selection.
    """
    normalized_seeds = tuple(seeds)
    if not normalized_seeds:
        raise ValueError("at least one seed is required")
    if any(not isinstance(seed, int) for seed in normalized_seeds):
        raise ValueError("seeds must be integers")
    if len(set(normalized_seeds)) != len(normalized_seeds):
        raise ValueError("seeds must be unique")
    if candidate_budget < 1 or candidate_budget > len(FIXED_HYPOTHESIS_POOL):
        raise ValueError("candidate_budget must be 1 or 2")

    rows: list[CandidateTrial] = []
    incumbent = Mechanism("zero_baseline", lambda context, intervention: 0.0)

    for seed in normalized_seeds:
        for task_index, target in enumerate(FEATURE_GRAMMAR):
            task_seed = seed * 1_000_003 + task_index * 9_176 + 41
            data_rng = random.Random(task_seed)
            discovery_cases = _make_cases(data_rng, target, 32, held_out=False)
            held_out_cases = _make_cases(data_rng, target, 32, held_out=True)
            baseline_discovery = _mse(incumbent, discovery_cases)
            baseline_held_out = _mse(incumbent, held_out_cases)

            guided_terms = sorted(
                FEATURE_GRAMMAR,
                key=lambda term: _explained_residual_energy(term, discovery_cases),
                reverse=True,
            )[:candidate_budget]
            random_rng = random.Random(task_seed ^ 0x5EEDC0DE)
            random_terms = random_rng.sample(list(FEATURE_GRAMMAR), candidate_budget)
            fixed_terms = list(FIXED_HYPOTHESIS_POOL[:candidate_budget])

            selections = (
                ("failure_guided", guided_terms, len(FEATURE_GRAMMAR)),
                ("random", random_terms, candidate_budget),
                ("fixed_pool", fixed_terms, candidate_budget),
            )
            for strategy, terms, scanned in selections:
                candidates = [_fit_term(term, discovery_cases) for term in terms]
                selected_model, selected_discovery = min(
                    candidates, key=lambda item: item[1]
                )
                selected_held_out = _mse(selected_model, held_out_cases)
                admitted = selected_discovery < baseline_discovery - 1e-12
                improved = baseline_held_out - selected_held_out > 1e-12
                rows.append(
                    CandidateTrial(
                        seed=seed,
                        target_term=target.name,
                        strategy=strategy,
                        selected_terms=tuple(term.name for term in terms),
                        candidate_budget=candidate_budget,
                        feature_terms_scanned=scanned,
                        candidate_models_scored=len(candidates),
                        baseline_discovery_mse=baseline_discovery,
                        selected_discovery_mse=selected_discovery,
                        baseline_held_out_mse=baseline_held_out,
                        selected_held_out_mse=selected_held_out,
                        recovered_target=target.name in {term.name for term in terms},
                        discovery_admission=admitted,
                        false_admission=admitted and not improved,
                    )
                )

    summaries = tuple(
        _summarize(strategy, [row for row in rows if row.strategy == strategy])
        for strategy in STRATEGIES
    )
    return CandidateBenchmarkReport(
        normalized_seeds,
        candidate_budget,
        tuple(rows),
        summaries,
    )
