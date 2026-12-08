"""Sequential exploration primitives for falsifiable mechanism discovery."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")
Label = TypeVar("Label")


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass
class CUSUM:
    """Two-sided tabular CUSUM with a declared in-control mean."""

    target_mean: float
    allowance: float
    threshold: float
    positive_sum: float = 0.0
    negative_sum: float = 0.0
    observations: int = 0

    def __post_init__(self) -> None:
        self.target_mean = _finite(self.target_mean, "target_mean")
        self.allowance = _finite(self.allowance, "allowance")
        self.threshold = _finite(self.threshold, "threshold")
        if self.allowance < 0 or self.threshold <= 0:
            raise ValueError("allowance must be non-negative and threshold positive")

    def update(self, observation: float) -> dict[str, float | int | bool | str | None]:
        value = _finite(observation, "observation")
        self.observations += 1
        deviation = value - self.target_mean
        self.positive_sum = max(0.0, self.positive_sum + deviation - self.allowance)
        self.negative_sum = max(0.0, self.negative_sum - deviation - self.allowance)
        direction = (
            "increase" if self.positive_sum > self.threshold
            else "decrease" if self.negative_sum > self.threshold
            else None
        )
        return {
            "observations": self.observations,
            "positive_statistic": self.positive_sum,
            "negative_statistic": self.negative_sum,
            "alarm": direction is not None,
            "direction": direction,
        }

    def reset(self) -> None:
        self.positive_sum = self.negative_sum = 0.0
        self.observations = 0


@dataclass
class PageHinkley:
    """Two-sided Page-Hinkley monitor with an online reference mean."""

    delta: float
    threshold: float
    mean: float = 0.0
    cumulative_positive: float = 0.0
    cumulative_negative: float = 0.0
    minimum_positive: float = 0.0
    minimum_negative: float = 0.0
    observations: int = 0

    def __post_init__(self) -> None:
        self.delta = _finite(self.delta, "delta")
        self.threshold = _finite(self.threshold, "threshold")
        if self.delta < 0 or self.threshold <= 0:
            raise ValueError("delta must be non-negative and threshold positive")

    def update(self, observation: float) -> dict[str, float | int | bool | str | None]:
        value = _finite(observation, "observation")
        self.observations += 1
        self.mean += (value - self.mean) / self.observations
        deviation = value - self.mean
        self.cumulative_positive += deviation - self.delta
        self.cumulative_negative += -deviation - self.delta
        self.minimum_positive = min(self.minimum_positive, self.cumulative_positive)
        self.minimum_negative = min(self.minimum_negative, self.cumulative_negative)
        positive = self.cumulative_positive - self.minimum_positive
        negative = self.cumulative_negative - self.minimum_negative
        direction = (
            "increase" if positive > self.threshold
            else "decrease" if negative > self.threshold
            else None
        )
        return {
            "observations": self.observations,
            "mean": self.mean,
            "positive_statistic": positive,
            "negative_statistic": negative,
            "alarm": direction is not None,
            "direction": direction,
        }

    def reset(self) -> None:
        self.mean = 0.0
        self.cumulative_positive = self.cumulative_negative = 0.0
        self.minimum_positive = self.minimum_negative = 0.0
        self.observations = 0


@dataclass(frozen=True)
class ExperimentScore:
    action: str
    information_gain: float
    expected_posterior_entropy: float
    cost: float
    risk: float
    utility: float


def _entropy(probabilities: Sequence[float]) -> float:
    return -sum(p * math.log(p) for p in probabilities if p > 0.0)


def score_experiments(
    prior: Mapping[Label, float],
    experiments: Mapping[str, Mapping[Label, Mapping[Label, float]]],
    *,
    costs: Mapping[str, float] | None = None,
    risks: Mapping[str, float] | None = None,
    cost_weight: float = 0.0,
    risk_weight: float = 0.0,
) -> list[ExperimentScore]:
    """Rank actions using IG minus explicit cost and risk penalties.

    experiments[action][outcome][hypothesis] = P(outcome | hypothesis, action).
    """
    if not prior or any(not math.isfinite(float(p)) or p < 0 for p in prior.values()):
        raise ValueError("prior must contain finite non-negative probabilities")
    if not math.isclose(sum(prior.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("prior probabilities must sum to one")
    if not experiments:
        raise ValueError("at least one candidate experiment is required")
    cost_weight = _finite(cost_weight, "cost_weight")
    risk_weight = _finite(risk_weight, "risk_weight")
    if cost_weight < 0 or risk_weight < 0:
        raise ValueError("penalty weights must be non-negative")

    prior_entropy = _entropy(list(prior.values()))
    scores = []
    for action, outcomes in experiments.items():
        if not outcomes:
            raise ValueError(f"experiment {action!r} has no outcomes")
        likelihoods = {}
        for outcome, by_hypothesis in outcomes.items():
            if set(by_hypothesis) != set(prior):
                raise ValueError("each outcome must define every hypothesis")
            likelihoods[outcome] = {}
            for hypothesis, raw in by_hypothesis.items():
                probability = _finite(raw, "likelihood")
                if not 0 <= probability <= 1:
                    raise ValueError("likelihoods must be in [0, 1]")
                likelihoods[outcome][hypothesis] = probability
        for hypothesis in prior:
            total = sum(likelihoods[outcome][hypothesis] for outcome in likelihoods)
            if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("outcome likelihoods must sum to one per hypothesis")

        expected_entropy = 0.0
        for outcome in likelihoods:
            p_outcome = sum(
                prior[h] * likelihoods[outcome][h] for h in prior
            )
            if p_outcome == 0:
                continue
            posterior = [
                prior[h] * likelihoods[outcome][h] / p_outcome for h in prior
            ]
            expected_entropy += p_outcome * _entropy(posterior)
        information_gain = max(0.0, prior_entropy - expected_entropy)
        cost = _finite((costs or {}).get(action, 0.0), "cost")
        risk = _finite((risks or {}).get(action, 0.0), "risk")
        if cost < 0 or risk < 0:
            raise ValueError("cost and risk must be non-negative")
        utility = information_gain - cost_weight * cost - risk_weight * risk
        scores.append(ExperimentScore(
            action, information_gain, expected_entropy, cost, risk, utility
        ))
    return sorted(scores, key=lambda score: (-score.utility, score.action))


@dataclass(frozen=True)
class Counterexample(Generic[T, Label]):
    index: int
    candidate: T
    predicted: Label
    observed: Label


def generate_counterexamples(
    candidates: Sequence[T],
    predict: Callable[[T], Label],
    evaluate: Callable[[T], Label],
    *,
    max_results: int = 10,
) -> list[Counterexample[T, Label]]:
    """Return bounded, reproducible disagreements against an executable oracle."""
    if max_results < 1:
        raise ValueError("max_results must be positive")
    found = []
    for index, candidate in enumerate(candidates):
        predicted = predict(candidate)
        observed = evaluate(candidate)
        if predicted != observed:
            found.append(Counterexample(index, candidate, predicted, observed))
            if len(found) >= max_results:
                break
    return found
