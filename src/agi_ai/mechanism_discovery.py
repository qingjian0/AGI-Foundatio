"""Finite hypothesis-space expansion with intervention and held-out checks.

The module can discover a missing mechanism only when a candidate generator
supplies it. It deliberately does not claim open-ended invention.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from statistics import mean, pvariance

Predictor = Callable[[Mapping[str, float], Mapping[str, float]], float]


@dataclass(frozen=True)
class Mechanism:
    name: str
    predict: Predictor


@dataclass(frozen=True)
class MechanismCase:
    context: Mapping[str, float]
    intervention: Mapping[str, float]
    outcome: float


@dataclass(frozen=True)
class MechanismScore:
    name: str
    mean_squared_error: float
    cases: int


@dataclass(frozen=True)
class ExpansionReport:
    baseline: MechanismScore
    candidate: MechanismScore | None
    accepted: bool
    reason: str


def _validate_cases(cases: Sequence[MechanismCase]) -> None:
    if not cases:
        raise ValueError("at least one case is required")
    for case in cases:
        if not math.isfinite(float(case.outcome)):
            raise ValueError("outcomes must be finite")
        for values in (case.context, case.intervention):
            if any(not math.isfinite(float(value)) for value in values.values()):
                raise ValueError("case values must be finite")


def score_mechanism(
    mechanism: Mechanism, cases: Sequence[MechanismCase]
) -> MechanismScore:
    """Score a mechanism by mean squared prediction error on supplied cases."""
    _validate_cases(cases)
    if not mechanism.name:
        raise ValueError("mechanism name must not be empty")
    errors = []
    for case in cases:
        prediction = float(mechanism.predict(case.context, case.intervention))
        if not math.isfinite(prediction):
            raise ValueError("mechanism predictions must be finite")
        errors.append((prediction - float(case.outcome)) ** 2)
    return MechanismScore(mechanism.name, mean(errors), len(errors))


def choose_discriminating_intervention(
    mechanisms: Sequence[Mechanism],
    candidate_interventions: Sequence[Mapping[str, float]],
    context: Mapping[str, float] | None = None,
) -> tuple[Mapping[str, float], float]:
    """Choose the intervention maximizing disagreement among current models.

    Disagreement is population variance of predicted outcomes. It is a
    transparent heuristic, not expected information gain unless a noise model
    and prior are supplied.
    """
    if len(mechanisms) < 2:
        raise ValueError("at least two mechanisms are required")
    if not candidate_interventions:
        raise ValueError("at least one candidate intervention is required")
    context = context or {}
    best: tuple[Mapping[str, float], float] | None = None
    for intervention in candidate_interventions:
        predictions = [
            float(mechanism.predict(context, intervention))
            for mechanism in mechanisms
        ]
        if any(not math.isfinite(value) for value in predictions):
            raise ValueError("mechanism predictions must be finite")
        disagreement = pvariance(predictions)
        if best is None or disagreement > best[1]:
            best = (intervention, disagreement)
    assert best is not None
    return best


def evaluate_hypothesis_expansion(
    baseline: Mechanism,
    candidate_pool: Sequence[Mechanism],
    discovery_cases: Sequence[MechanismCase],
    held_out_cases: Sequence[MechanismCase],
    *,
    minimum_improvement: float = 0.0,
) -> ExpansionReport:
    """Evaluate externally proposed mechanisms without held-out tuning.

    Candidates are ranked on discovery cases, then the best is tested once on
    held-out cases. The incumbent is also scored on both splits. A candidate
    is accepted only if it improves held-out MSE by the requested margin.
    """
    _validate_cases(discovery_cases)
    _validate_cases(held_out_cases)
    margin = float(minimum_improvement)
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("minimum_improvement must be finite and non-negative")
    if not candidate_pool:
        baseline_score = score_mechanism(baseline, held_out_cases)
        return ExpansionReport(baseline_score, None, False, "empty_candidate_pool")

    discovery_baseline = score_mechanism(baseline, discovery_cases)
    ranked = sorted(
        (
            (score_mechanism(candidate, discovery_cases), candidate)
            for candidate in candidate_pool
            if candidate.name != baseline.name
        ),
        key=lambda item: item[0].mean_squared_error,
    )
    if not ranked:
        return ExpansionReport(
            score_mechanism(baseline, held_out_cases), None, False,
            "no_distinct_candidates",
        )
    _, selected = ranked[0]
    held_baseline = score_mechanism(baseline, held_out_cases)
    held_candidate = score_mechanism(selected, held_out_cases)
    improvement = held_baseline.mean_squared_error - held_candidate.mean_squared_error
    accepted = improvement >= margin and held_candidate.mean_squared_error < held_baseline.mean_squared_error
    reason = "held_out_improvement" if accepted else "held_out_test_rejected_candidate"
    # Keep the discovery baseline score in the evaluation path so the
    # candidate selection protocol is explicit and inspectable.
    _ = discovery_baseline
    return ExpansionReport(held_baseline, held_candidate, accepted, reason)
