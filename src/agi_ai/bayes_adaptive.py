"""Exact finite Bayes-adaptive filtering over hidden state and model identity.

This module keeps the joint posterior P(state, model | history). Model identity is
static within an episode; physical state evolves under the selected model.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import TypeVar

State = TypeVar("State", bound=Hashable)
Observation = TypeVar("Observation", bound=Hashable)


def _normalized(values: Mapping[Hashable, float], label: str) -> dict[Hashable, float]:
    if not values:
        raise ValueError(f"{label} must not be empty")
    result: dict[Hashable, float] = {}
    for key, raw in values.items():
        value = float(raw)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{label} probabilities must be finite and non-negative")
        result[key] = value
    total = sum(result.values())
    if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{label} probabilities must sum to 1.0, got {total}")
    return {key: value / total for key, value in result.items()}


@dataclass(frozen=True)
class FiniteDynamicsModel:
    """One candidate environment mechanism with transition and emission laws."""

    model_id: str
    transitions: Mapping[tuple[Hashable, str], Mapping[Hashable, float]]
    emissions: Mapping[Hashable, Mapping[Hashable, float]]


@dataclass(frozen=True)
class JointBeliefSnapshot:
    """Joint posterior and uncertainty decomposition, all entropies in nats."""

    probabilities: tuple[tuple[tuple[Hashable, str], float], ...]
    state_entropy_nats: float
    model_entropy_nats: float
    joint_entropy_nats: float
    state_model_mutual_information_nats: float
    effective_joint_support: float


class JointStateModelBeliefFilter:
    """Exact finite Bayesian filter over hidden state and unknown model identity.

    For each action a and observation o:
      b'(s', theta) ∝ O_theta(o | s') *
          sum_s T_theta(s' | s, a) b(s, theta).

    The model identity theta is static. Candidate model tables are supplied as
    hypotheses; this class performs Bayesian model selection, not model discovery
    outside the supplied hypothesis class.
    """

    def __init__(
        self,
        *,
        states: tuple[Hashable, ...],
        models: tuple[FiniteDynamicsModel, ...],
        prior: Mapping[tuple[Hashable, str], float],
    ) -> None:
        if not states or len(set(states)) != len(states):
            raise ValueError("states must be non-empty and unique")
        if not models or len({model.model_id for model in models}) != len(models):
            raise ValueError("models must be non-empty with unique model_id values")
        self.states = states
        self._state_set = set(states)
        self.models = {model.model_id: model for model in models}
        if any(not model_id for model_id in self.models):
            raise ValueError("model_id must be non-empty")

        self._transitions: dict[str, dict[tuple[Hashable, str], dict[Hashable, float]]] = {}
        self._emissions: dict[str, dict[Hashable, dict[Hashable, float]]] = {}
        for model in models:
            transition_table = {}
            for key, distribution in model.transitions.items():
                state, action = key
                if state not in self._state_set or not action:
                    raise ValueError("transition keys require known states and non-empty actions")
                normalized = _normalized(distribution, "transition")
                if not set(normalized).issubset(self._state_set):
                    raise ValueError("transition destinations must be known states")
                transition_table[key] = normalized
            emission_table = {}
            for state, distribution in model.emissions.items():
                if state not in self._state_set:
                    raise ValueError("emission table contains an unknown state")
                emission_table[state] = _normalized(distribution, "emission")
            if set(emission_table) != self._state_set:
                raise ValueError("every model must define emissions for every state")
            self._transitions[model.model_id] = transition_table
            self._emissions[model.model_id] = emission_table

        normalized_prior = _normalized(prior, "joint prior")
        for state, model_id in normalized_prior:
            if state not in self._state_set or model_id not in self.models:
                raise ValueError("joint prior contains an unknown state or model")
        self._prior = dict(normalized_prior)
        self._belief = dict(normalized_prior)

    @property
    def belief(self) -> dict[tuple[Hashable, str], float]:
        """Return a defensive copy of the joint posterior."""
        return dict(self._belief)

    def reset(
        self, prior: Mapping[tuple[Hashable, str], float] | None = None
    ) -> JointBeliefSnapshot:
        """Reset to the configured joint prior or a supplied joint distribution."""
        selected = self._prior if prior is None else _normalized(prior, "joint prior")
        for state, model_id in selected:
            if state not in self._state_set or model_id not in self.models:
                raise ValueError("joint prior contains an unknown state or model")
        self._belief = dict(selected)
        return self.snapshot()

    def predict_joint(self, action: str) -> dict[tuple[Hashable, str], float]:
        """Predict the joint state/model distribution before the next observation."""
        if not action:
            raise ValueError("action must be non-empty")
        predicted = {(state, model_id): 0.0
                     for state in self.states for model_id in self.models}
        for (state, model_id), mass in self._belief.items():
            transition = self._transitions[model_id].get((state, action))
            if transition is None:
                raise KeyError(f"missing transition for model={model_id!r}, action={action!r}")
            for next_state, probability in transition.items():
                predicted[(next_state, model_id)] += mass * probability
        return {key: value for key, value in predicted.items() if value > 0.0}

    def predict_observations(self, action: str) -> dict[Hashable, float]:
        """Return the predictive observation law marginalized over state and model."""
        predicted: dict[Hashable, float] = {}
        for (state, model_id), mass in self.predict_joint(action).items():
            for observation, likelihood in self._emissions[model_id][state].items():
                predicted[observation] = predicted.get(observation, 0.0) + mass * likelihood
        return predicted

    def update(self, action: str, observation: Hashable) -> JointBeliefSnapshot:
        """Apply a joint Bayesian predict-correct update atomically."""
        predicted = self.predict_joint(action)
        unnormalized = {
            (state, model_id): mass * self._emissions[model_id][state].get(observation, 0.0)
            for (state, model_id), mass in predicted.items()
        }
        evidence = sum(unnormalized.values())
        if evidence <= 0.0:
            raise ValueError("observation has zero probability under the current joint belief")
        posterior = {
            key: mass / evidence for key, mass in unnormalized.items() if mass > 0.0
        }
        self._belief = posterior
        return self.snapshot()

    @staticmethod
    def _entropy(distribution: Mapping[Hashable, float]) -> float:
        return -sum(p * math.log(p) for p in distribution.values() if p > 0.0)

    def marginals(self) -> tuple[dict[Hashable, float], dict[str, float]]:
        """Return state and model marginals derived from the joint posterior."""
        states = {state: 0.0 for state in self.states}
        models = {model_id: 0.0 for model_id in self.models}
        for (state, model_id), mass in self._belief.items():
            states[state] += mass
            models[model_id] += mass
        return (
            {key: value for key, value in states.items() if value > 0.0},
            {key: value for key, value in models.items() if value > 0.0},
        )

    def snapshot(self) -> JointBeliefSnapshot:
        """Report separate state/model uncertainty and their statistical coupling."""
        state_marginal, model_marginal = self.marginals()
        state_entropy = self._entropy(state_marginal)
        model_entropy = self._entropy(model_marginal)
        joint_entropy = self._entropy(self._belief)
        mutual_information = max(0.0, state_entropy + model_entropy - joint_entropy)
        return JointBeliefSnapshot(
            probabilities=tuple(self._belief.items()),
            state_entropy_nats=state_entropy,
            model_entropy_nats=model_entropy,
            joint_entropy_nats=joint_entropy,
            state_model_mutual_information_nats=mutual_information,
            effective_joint_support=math.exp(joint_entropy),
        )

    def most_likely_model(self) -> tuple[str, float]:
        """Return the MAP model and its marginal posterior probability."""
        _, models = self.marginals()
        return max(models.items(), key=lambda item: item[1])
