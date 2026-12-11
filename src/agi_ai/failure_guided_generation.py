"""Failure-guided, finite-grammar mechanism candidate generation.

Candidates are residual corrections over a caller-declared feature grammar.
This is bounded program search, not open-ended mechanism invention.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from agi_ai.mechanism_discovery import Mechanism, MechanismCase

FeatureKind = Literal["context", "intervention", "interaction", "square"]


@dataclass(frozen=True)
class FeatureTerm:
    kind: FeatureKind
    first: str
    second: str | None = None

    @property
    def name(self) -> str:
        if self.kind == "interaction":
            return f"context:{self.first}*intervention:{self.second}"
        if self.kind == "square":
            return f"intervention:{self.first}^2"
        return f"{self.kind}:{self.first}"

    def evaluate(self, case: MechanismCase) -> float:
        if self.kind == "context":
            value = case.context.get(self.first, 0.0)
        elif self.kind == "intervention":
            value = case.intervention.get(self.first, 0.0)
        elif self.kind == "square":
            value = case.intervention.get(self.first, 0.0) ** 2
        else:
            if self.second is None:
                raise ValueError("interaction requires a second feature")
            value = case.context.get(self.first, 0.0) * case.intervention.get(self.second, 0.0)
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("feature values must be finite")
        return result


@dataclass(frozen=True)
class CandidateGenerationReport:
    candidates: tuple[Mechanism, ...]
    attempted_terms: int
    usable_terms: int


def generate_residual_candidates(
    incumbent: Mechanism,
    discovery_cases: Sequence[MechanismCase],
    grammar: Sequence[FeatureTerm],
    *,
    minimum_residual_correlation: float = 0.0,
) -> CandidateGenerationReport:
    """Fit one-coefficient residual corrections using discovery data only.

    For each grammar term phi, fit alpha = <phi,residual>/<phi,phi>.
    Candidates predict incumbent(x) + alpha*phi(x). Terms with no variance
    are skipped. The optional threshold is absolute normalized correlation.
    """
    if not discovery_cases:
        raise ValueError("at least one discovery case is required")
    threshold = float(minimum_residual_correlation)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("minimum_residual_correlation must be in [0, 1]")
    residuals: list[float] = []
    for case in discovery_cases:
        prediction = float(incumbent.predict(case.context, case.intervention))
        if not math.isfinite(prediction) or not math.isfinite(float(case.outcome)):
            raise ValueError("predictions and outcomes must be finite")
        residuals.append(float(case.outcome) - prediction)

    generated: list[Mechanism] = []
    usable = 0
    for term in grammar:
        values = [term.evaluate(case) for case in discovery_cases]
        denominator = sum(value * value for value in values)
        if denominator <= 1e-15:
            continue
        usable += 1
        numerator = sum(value * residual for value, residual in zip(values, residuals))
        residual_energy = sum(value * value for value in residuals)
        norm = math.sqrt(denominator * residual_energy)
        correlation = abs(numerator) / norm if norm > 1e-15 else 0.0
        if correlation < threshold:
            continue
        coefficient = numerator / denominator
        def predict(context, intervention, *, _term=term, _alpha=coefficient, _base=incumbent):
            case = MechanismCase(context, intervention, 0.0)
            return float(_base.predict(context, intervention)) + _alpha * _term.evaluate(case)
        generated.append(Mechanism(f"{incumbent.name}+residual[{term.name}]", predict))
    return CandidateGenerationReport(tuple(generated), len(grammar), usable)
