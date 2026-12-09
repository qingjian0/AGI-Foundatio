"""Observation-only agent inputs and predictive baselines for UAGI-027.

The agent-facing module depends on public Observation values and its own history.
It does not import or accept WorldState, WorldSpec, simulator seeds, or evaluator labels.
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


class HistoryLookupModel:
    """B1-style finite-history lookup for action-conditioned prediction.

    This baseline can distinguish histories that end in the same observation.
    It is still a finite lookup table, not a Bayesian posterior or learned latent
    state model. Unseen histories return None rather than a fabricated prediction.
    """

    def __init__(self) -> None:
        self._counts: dict[
            tuple[tuple[AgentEvent, ...], str], Counter[Observation]
        ] = {}

    def update(
        self,
        history: tuple[AgentEvent, ...],
        action: str,
        next_observation: Observation,
    ) -> None:
        if not history:
            raise ValueError("history must be non-empty")
        if not action:
            raise ValueError("action must be non-empty")
        key = (history, action)
        self._counts.setdefault(key, Counter())[next_observation] += 1

    def predict(
        self,
        history: tuple[AgentEvent, ...],
        action: str,
    ) -> ObservationPrediction | None:
        outcomes = self._counts.get((history, action))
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
        return self.predict(history.snapshot(), action)

    def transition_count(self) -> int:
        return sum(sum(outcomes.values()) for outcomes in self._counts.values())


class ObservationBeliefTracker:
    """Architecture-neutral history-conditioned predictive-state interface.

    The default implementation is a finite-history lookup baseline. Its internal
    history is predictive state, not a normalized posterior over hidden states.
    A Bayesian filter or recurrent neural model can implement the same API later.
    """

    def __init__(
        self,
        model: HistoryLookupModel | ObservationLookupModel | None = None,
        *,
        history_length: int = 16,
    ) -> None:
        self.model = model if model is not None else HistoryLookupModel()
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
