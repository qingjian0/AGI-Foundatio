"""Observation-only agent inputs and predictive baseline for UAGI-027.

This module deliberately depends on the public Observation value only. It does not
import or accept WorldState, WorldSpec, simulator seeds, or evaluator labels.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

from agi_ai.world_model import Observation


@dataclass(frozen=True)
class AgentEvent:
    """One agent-visible interaction record; hidden simulator state is excluded."""

    observation: Observation
    previous_action: str | None
    reward: float
    done: bool


@dataclass(frozen=True)
class ObservationPrediction:
    """Most likely next observation and empirical uncertainty metadata."""

    observation: Observation
    confidence: float
    visits: int


class ObservationHistory:
    """Bounded agent-side history with explicit episode reset semantics."""

    def __init__(self, max_length: int = 16) -> None:
        if max_length < 1:
            raise ValueError("max_length must be positive")
        self.max_length = max_length
        self._events: deque[AgentEvent] = deque(maxlen=max_length)

    def reset(self, initial_observation: Observation) -> None:
        self._events.clear()
        self._events.append(
            AgentEvent(
                observation=initial_observation,
                previous_action=None,
                reward=0.0,
                done=False,
            )
        )

    def update(
        self,
        previous_action: str,
        observation: Observation,
        reward: float,
        done: bool,
    ) -> None:
        if not self._events:
            raise RuntimeError("reset must be called before update")
        if not previous_action:
            raise ValueError("previous_action must be non-empty")
        self._events.append(
            AgentEvent(observation, previous_action, float(reward), bool(done))
        )

    @property
    def current(self) -> AgentEvent:
        if not self._events:
            raise RuntimeError("history is empty; call reset first")
        return self._events[-1]

    def snapshot(self) -> tuple[AgentEvent, ...]:
        return tuple(self._events)


class ObservationLookupModel:
    """B3 baseline: empirical one-step lookup keyed by (observation, action)."""

    def __init__(self) -> None:
        self._counts: dict[tuple[Observation, str], Counter[Observation]] = {}

    def update(
        self,
        observation: Observation,
        action: str,
        next_observation: Observation,
    ) -> None:
        if not action:
            raise ValueError("action must be non-empty")
        key = (observation, action)
        self._counts.setdefault(key, Counter())[next_observation] += 1

    def predict(
        self,
        observation: Observation,
        action: str,
    ) -> ObservationPrediction | None:
        outcomes = self._counts.get((observation, action))
        if not outcomes:
            return None
        predicted, count = outcomes.most_common(1)[0]
        visits = sum(outcomes.values())
        return ObservationPrediction(predicted, count / visits, visits)

    def predict_from_history(
        self,
        history: ObservationHistory,
        action: str,
    ) -> ObservationPrediction | None:
        return self.predict(history.current.observation, action)

    def transition_count(self) -> int:
        return sum(sum(outcomes.values()) for outcomes in self._counts.values())


class ObservationBeliefTracker:
    """Architecture-neutral API backed by the B3 observation-lookup baseline.

    This first increment tracks an observable predictive state, not a posterior
    over hidden simulator states. A latent-state filter can implement the same API
    once the benchmark exposes identifiable hidden-state hypotheses.
    """

    def __init__(
        self,
        model: ObservationLookupModel | None = None,
        *,
        history_length: int = 16,
    ) -> None:
        self.model = model or ObservationLookupModel()
        self.history = ObservationHistory(history_length)

    def reset(self, initial_observation: Observation) -> None:
        self.history.reset(initial_observation)

    def update(
        self,
        previous_action: str,
        observation: Observation,
        reward: float,
        done: bool,
    ) -> None:
        self.history.update(previous_action, observation, reward, done)

    def predict(self, action: str) -> ObservationPrediction | None:
        return self.model.predict_from_history(self.history, action)

    def snapshot(self) -> tuple[AgentEvent, ...]:
        return self.history.snapshot()
