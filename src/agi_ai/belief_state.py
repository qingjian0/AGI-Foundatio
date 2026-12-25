"""Exact finite-state Bayesian filtering for partially observable environments."""
from __future__ import annotations

import math
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import TypeVar

from agi_ai.world_model import ACTIONS, GridWorld, Observation, WorldState

State = TypeVar("State", bound=Hashable)
ObservationValue = TypeVar("ObservationValue", bound=Hashable)


def _normalize(
    distribution: Mapping[State, float], *, label: str
) -> dict[State, float]:
    if not distribution:
        raise ValueError(f"{label} distribution must not be empty")
    values: dict[State, float] = {}
    for state, probability in distribution.items():
        value = float(probability)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{label} probabilities must be finite and non-negative")
        values[state] = value
    total = sum(values.values())
    if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{label} probabilities must sum to 1.0, got {total}")
    return {state: probability / total for state, probability in values.items()}


@dataclass(frozen=True)
class BeliefSnapshot:
    """Immutable summary of a normalized latent-state distribution."""

    probabilities: tuple[tuple[Hashable, float], ...]
    entropy_nats: float
    effective_states: float


@dataclass(frozen=True)
class ObservableQuotient:
    """Finite observable-equivalence classes induced by an action family."""

    classes: tuple[tuple[Hashable, ...], ...]
    state_to_class: Mapping[Hashable, int]

    def aggregate(self, belief: Mapping[Hashable, float]) -> dict[int, float]:
        """Push a latent-state posterior forward onto observable classes."""
        if not belief or not set(belief).issubset(self.state_to_class):
            raise ValueError("belief must contain known quotient states")
        total = sum(float(value) for value in belief.values())
        if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("belief probabilities must sum to 1.0")
        result = {index: 0.0 for index in range(len(self.classes))}
        for state, probability in belief.items():
            value = float(probability)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("belief probabilities must be finite and non-negative")
            result[self.state_to_class[state]] += value
        return result

    def entropy(self, belief: Mapping[Hashable, float]) -> float:
        """Compute entropy after quotient aggregation, in nats."""
        return -sum(
            probability * math.log(probability)
            for probability in self.aggregate(belief).values()
            if probability > 0.0
        )


class FiniteBeliefFilter:
    """Bayesian filter over a finite POMDP with known transition/emission tables.

    The filter performs predict-then-correct updates:
      b'(s') ∝ P(o' | s') Σ_s P(s' | s, a) b(s).

    Transition and observation tables are model inputs, not hidden-state labels.
    """

    def __init__(
        self,
        *,
        states: tuple[State, ...],
        transitions: Mapping[tuple[State, str], Mapping[State, float]],
        emissions: Mapping[State, Mapping[ObservationValue, float]],
        prior: Mapping[State, float],
    ) -> None:
        if not states or len(set(states)) != len(states):
            raise ValueError("states must be non-empty and unique")
        self.states = states
        self._state_set = set(states)
        self._transitions: dict[tuple[State, str], dict[State, float]] = {}
        self._emissions: dict[State, dict[ObservationValue, float]] = {}

        for key, distribution in transitions.items():
            state, action = key
            if state not in self._state_set or not action:
                raise ValueError("transition keys must use known states and non-empty actions")
            normalized = _normalize(distribution, label="transition")
            if not set(normalized).issubset(self._state_set):
                raise ValueError("transition destinations must be known states")
            self._transitions[key] = normalized

        for state, distribution in emissions.items():
            if state not in self._state_set:
                raise ValueError("emission table contains an unknown state")
            self._emissions[state] = _normalize(distribution, label="emission")
        if set(self._emissions) != self._state_set:
            raise ValueError("every state must have an observation distribution")

        self._prior = self._validated_prior(prior)
        self._belief = dict(self._prior)

    def _validated_prior(self, prior: Mapping[State, float]) -> dict[State, float]:
        normalized = _normalize(prior, label="prior")
        if not set(normalized).issubset(self._state_set):
            raise ValueError("prior contains an unknown state")
        return normalized

    @property
    def belief(self) -> dict[State, float]:
        """Return a defensive copy of the current posterior."""
        return dict(self._belief)

    def reset(self, prior: Mapping[State, float] | None = None) -> BeliefSnapshot:
        """Reset the filter to its configured prior or a supplied normalized prior."""
        self._belief = self._validated_prior(self._prior if prior is None else prior)
        return self.snapshot()

    def predict_states(self, action: str) -> dict[State, float]:
        """Return the action-conditioned predictive distribution before observing."""
        predicted = {state: 0.0 for state in self.states}
        for state, belief_probability in self._belief.items():
            transition = self._transitions.get((state, action))
            if transition is None:
                raise KeyError(f"missing transition model for action {action!r}")
            for next_state, transition_probability in transition.items():
                predicted[next_state] += belief_probability * transition_probability
        return {
            state: probability
            for state, probability in predicted.items()
            if probability > 0.0
        }

    def predict_observations(self, action: str) -> dict[ObservationValue, float]:
        """Return the predictive observation distribution after an action."""
        predicted: dict[ObservationValue, float] = {}
        for state, state_probability in self.predict_states(action).items():
            for observation, likelihood in self._emissions[state].items():
                predicted[observation] = (
                    predicted.get(observation, 0.0) + state_probability * likelihood
                )
        return predicted

    def expected_information_gain(self, action: str) -> float:
        """Return expected posterior-entropy reduction for an action, in nats."""
        prior_entropy = -sum(
            probability * math.log(probability)
            for probability in self._belief.values()
            if probability > 0.0
        )
        observation_distribution = self.predict_observations(action)
        expected_posterior_entropy = 0.0
        predicted_states = self.predict_states(action)
        for observation, observation_probability in observation_distribution.items():
            unnormalized = {
                state: probability * self._emissions[state].get(observation, 0.0)
                for state, probability in predicted_states.items()
            }
            evidence = sum(unnormalized.values())
            if evidence <= 0.0:
                continue
            posterior_entropy = -sum(
                (probability / evidence) * math.log(probability / evidence)
                for probability in unnormalized.values()
                if probability > 0.0
            )
            expected_posterior_entropy += observation_probability * posterior_entropy
        return max(0.0, prior_entropy - expected_posterior_entropy)

    def select_information_gain_action(self, actions: tuple[str, ...]) -> tuple[str, float]:
        """Choose the action with greatest expected information gain.

        Ties are resolved by the supplied action order for reproducibility.
        """
        if not actions:
            raise ValueError("actions must not be empty")
        gains = [(action, self.expected_information_gain(action)) for action in actions]
        return max(gains, key=lambda item: item[1])

    def expected_quotient_information_gain(
        self, action: str, quotient: ObservableQuotient
    ) -> float:
        """Expected entropy reduction over observable classes, in nats."""
        prior_entropy = quotient.entropy(self._belief)
        predicted_states = self.predict_states(action)
        observation_distribution = self.predict_observations(action)
        expected_posterior_entropy = 0.0
        for observation, observation_probability in observation_distribution.items():
            unnormalized = {
                state: probability * self._emissions[state].get(observation, 0.0)
                for state, probability in predicted_states.items()
            }
            evidence = sum(unnormalized.values())
            if evidence <= 0.0:
                continue
            posterior = {
                state: probability / evidence
                for state, probability in unnormalized.items()
                if probability > 0.0
            }
            expected_posterior_entropy += (
                observation_probability * quotient.entropy(posterior)
            )
        return max(0.0, prior_entropy - expected_posterior_entropy)

    def update(self, action: str, observation: ObservationValue) -> BeliefSnapshot:
        """Apply one action/observation pair and return the normalized posterior."""
        predicted = self.predict_states(action)
        unnormalized = {
            state: probability * self._emissions[state].get(observation, 0.0)
            for state, probability in predicted.items()
        }
        evidence = sum(unnormalized.values())
        if evidence <= 0.0:
            raise ValueError("observation has zero probability under the current belief")
        # Commit only after a valid posterior has been computed.
        self._belief = {
            state: probability / evidence
            for state, probability in unnormalized.items()
            if probability > 0.0
        }
        return self.snapshot()

    def snapshot(self) -> BeliefSnapshot:
        """Return entropy and effective support size for diagnostics."""
        entropy = -sum(
            probability * math.log(probability)
            for probability in self._belief.values()
            if probability > 0.0
        )
        return BeliefSnapshot(
            probabilities=tuple(self._belief.items()),
            entropy_nats=entropy,
            effective_states=math.exp(entropy),
        )

    def most_likely_state(self) -> tuple[State, float]:
        """Return the MAP state and its posterior probability."""
        return max(self._belief.items(), key=lambda item: item[1])


def build_gridworld_belief_filter(
    world: GridWorld,
    *,
    initial_position: tuple[int, int] = (0, 0),
    key_collected: bool = False,
) -> FiniteBeliefFilter:
    """Build an exact known-dynamics filter whose latent state includes map phase.

    The helper is an oracle-model baseline: it knows the world specification and
    transition rules, but the filter update receives only actions and observations.
    It is intended for small finite worlds, not as a scalable learned model.
    """
    spec = world.spec
    if not spec.in_bounds(initial_position):
        raise ValueError("initial position is outside the world")
    if initial_position in spec.static_obstacles:
        raise ValueError("initial position cannot be an obstacle")
    if initial_position == spec.key_position:
        key_collected = True
    if initial_position == spec.door_position and not key_collected:
        raise ValueError("initial position cannot be a locked door")

    states: list[WorldState] = []
    for y in range(spec.height):
        for x in range(spec.width):
            position = (x, y)
            if position in spec.static_obstacles:
                continue
            for has_key in (False, True):
                if position == spec.key_position and not has_key:
                    continue
                if position == spec.door_position and not has_key:
                    continue
                for phase in range(spec.period):
                    states.append(WorldState(x, y, phase, has_key))
    state_tuple = tuple(states)
    state_set = set(state_tuple)
    transitions: dict[tuple[WorldState, str], dict[WorldState, float]] = {}
    emissions: dict[WorldState, dict[Observation, float]] = {}
    for state in state_tuple:
        emissions[state] = {world.observe(state): 1.0}
        for action in ACTIONS:
            next_state = world.step(state, action).next_state
            if next_state not in state_set:
                raise ValueError("world produced a state outside the enumerated state space")
            transitions[(state, action)] = {next_state: 1.0}

    initial_states = [
        WorldState(
            initial_position[0],
            initial_position[1],
            phase,
            key_collected,
        )
        for phase in range(spec.period)
    ]
    prior = {state: 1.0 / len(initial_states) for state in initial_states}
    return FiniteBeliefFilter(
        states=state_tuple,
        transitions=transitions,
        emissions=emissions,
        prior=prior,
    )


def compute_observable_quotient(
    *,
    states: tuple[State, ...],
    actions: tuple[str, ...],
    transitions: Mapping[tuple[State, str], Mapping[State, float]],
    emissions: Mapping[State, Mapping[ObservationValue, float]],
    tolerance: float = 1e-12,
) -> ObservableQuotient:
    """Compute the coarsest finite probabilistic-bisimulation observation quotient.

    Two states remain equivalent only when their current observation laws match
    and, for every admissible action, their joint next-observation/next-class
    distributions match. Partition refinement continues to a fixed point, so
    distinctions visible only after multi-step action sequences are retained.
    """
    if not states or len(set(states)) != len(states):
        raise ValueError("states must be non-empty and unique")
    if not actions or any(not action for action in actions):
        raise ValueError("actions must be non-empty strings")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    state_set = set(states)

    emission_tables: dict[State, dict[ObservationValue, float]] = {}
    observation_values: list[ObservationValue] = []
    for state in states:
        if state not in emissions:
            raise ValueError("every state must have an emission distribution")
        distribution = _normalize(emissions[state], label="emission")
        emission_tables[state] = distribution
        for observation in distribution:
            if observation not in observation_values:
                observation_values.append(observation)

    transition_tables: dict[tuple[State, str], dict[State, float]] = {}
    for state in states:
        for action in actions:
            key = (state, action)
            if key not in transitions:
                raise ValueError(f"missing transition distribution for {key!r}")
            distribution = _normalize(transitions[key], label="transition")
            if not set(distribution).issubset(state_set):
                raise ValueError("transition destinations must be known states")
            transition_tables[key] = distribution

    def bucket(probability: float) -> int:
        return round(probability / tolerance)

    def assign_partition(
        signatures: Mapping[State, tuple[object, ...]]
    ) -> dict[State, int]:
        signature_ids: dict[tuple[object, ...], int] = {}
        result: dict[State, int] = {}
        for state in states:
            signature = signatures[state]
            if signature not in signature_ids:
                signature_ids[signature] = len(signature_ids)
            result[state] = signature_ids[signature]
        return result

    initial_signatures = {
        state: tuple(
            bucket(emission_tables[state].get(observation, 0.0))
            for observation in observation_values
        )
        for state in states
    }
    partition = assign_partition(initial_signatures)

    while True:
        block_count = len(set(partition.values()))
        signatures: dict[State, tuple[object, ...]] = {}
        for state in states:
            action_signatures = []
            for action in actions:
                joint: dict[tuple[ObservationValue, int], float] = {}
                for next_state, transition_probability in transition_tables[
                    (state, action)
                ].items():
                    next_block = partition[next_state]
                    for observation, emission_probability in emission_tables[
                        next_state
                    ].items():
                        key = (observation, next_block)
                        joint[key] = joint.get(key, 0.0) + (
                            transition_probability * emission_probability
                        )
                action_signatures.append(
                    tuple(
                        bucket(joint.get((observation, block), 0.0))
                        for observation in observation_values
                        for block in range(block_count)
                    )
                )
            signatures[state] = (partition[state], *action_signatures)

        refined = assign_partition(signatures)
        if refined == partition:
            break
        partition = refined

    class_members: list[list[Hashable]] = [
        [] for _ in range(len(set(partition.values())))
    ]
    for state in states:
        class_members[partition[state]].append(state)
    return ObservableQuotient(
        classes=tuple(tuple(members) for members in class_members),
        state_to_class=dict(partition),
    )
