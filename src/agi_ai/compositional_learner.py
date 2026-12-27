"""Version-space learner for reusable Boolean transition mechanisms.

The learner is an exhaustive, interpretable baseline for small discrete worlds.
It learns only from supplied (state, trigger, next_state) observations and does
not access the simulator's hidden mechanism definitions.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from agi_ai.compositional_world import WorldState


@dataclass(frozen=True)
class _MechanismHypothesis:
    """One conjunctive precondition and a Boolean effect, or an explicit no-op."""

    preconditions: tuple[tuple[str, bool], ...] = ()
    effect: bool = False
    no_op: bool = False

    def applies(self, state: WorldState) -> bool:
        if self.no_op:
            return False
        values = state.as_dict()
        return all(values[name] == value for name, value in self.preconditions)

    def predict(self, state: WorldState, variable: str) -> bool:
        if self.no_op or not self.applies(state):
            return state.get(variable)
        return self.effect

    @property
    def complexity(self) -> int:
        # Explicit persistence is the zero-complexity default; learned rules
        # pay one unit for the mechanism plus one per literal in its precondition.
        return 0 if self.no_op else 1 + len(self.preconditions)


@dataclass(frozen=True)
class _Observation:
    before: WorldState
    after: WorldState


class OnlineMechanismLearner:
    """Learn trigger-conditioned local mechanisms with an MDL-style prior.

    Each trigger/output pair maintains a version space of conjunctive rules.
    With prefer_simple, prediction uses minimum-complexity hypotheses and
    abstains if those equally preferred hypotheses disagree.
    """

    def __init__(self, variables: tuple[str, ...], *, prefer_simple: bool = False) -> None:
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("variables must be non-empty and unique")
        self.prefer_simple = prefer_simple
        self.variables = tuple(sorted(variables))
        self._observations: dict[str, list[_Observation]] = {}
        self._hypotheses: dict[str, dict[str, set[_MechanismHypothesis]]] = {}

    def _candidate_space(self, variable: str) -> set[_MechanismHypothesis]:
        # The output variable is excluded because mechanisms update the output
        # only when their precondition holds; otherwise the value persists.
        inputs = tuple(name for name in self.variables if name != variable)
        candidates = {
            _MechanismHypothesis(
                tuple(
                    (name, value)
                    for name, value in zip(inputs, pattern, strict=True)
                    if value is not None
                ),
                effect,
            )
            for pattern in product((None, False, True), repeat=len(inputs))
            for effect in (False, True)
        }
        candidates.add(_MechanismHypothesis(no_op=True))
        return candidates

    def _ensure_trigger(self, trigger: str) -> None:
        if not trigger:
            raise ValueError("trigger must be non-empty")
        if trigger not in self._observations:
            self._observations[trigger] = []
            self._hypotheses[trigger] = {
                variable: self._candidate_space(variable)
                for variable in self.variables
            }

    def observe(
        self,
        before: WorldState,
        trigger: str,
        after: WorldState,
    ) -> None:
        """Add one transition sample for a single action/event trigger."""
        if set(before.as_dict()) != set(self.variables):
            raise ValueError("before-state schema does not match learner")
        if set(after.as_dict()) != set(self.variables):
            raise ValueError("after-state schema does not match learner")
        self._ensure_trigger(trigger)
        self._observations[trigger].append(_Observation(before, after))

        for variable in self.variables:
            observed_value = after.get(variable)
            survivors = {
                hypothesis
                for hypothesis in self._hypotheses[trigger][variable]
                if hypothesis.predict(before, variable) == observed_value
            }
            self._hypotheses[trigger][variable] = survivors

    def _preferred_hypotheses(
        self, trigger: str, variable: str
    ) -> set[_MechanismHypothesis]:
        survivors = self._hypotheses[trigger][variable]
        if not survivors:
            return set()
        if not self.prefer_simple:
            return survivors
        minimum = min(item.complexity for item in survivors)
        return {item for item in survivors if item.complexity == minimum}

    def predict(self, state: WorldState, trigger: str) -> WorldState | None:
        """Predict if the selected hypotheses agree on every variable."""
        if set(state.as_dict()) != set(self.variables):
            raise ValueError("state schema does not match learner")
        self._ensure_trigger(trigger)
        if not self._observations[trigger]:
            return None
        predicted: dict[str, bool] = {}
        for variable in self.variables:
            hypotheses = self._preferred_hypotheses(trigger, variable)
            outputs = {
                hypothesis.predict(state, variable) for hypothesis in hypotheses
            }
            if len(outputs) != 1:
                return None
            predicted[variable] = next(iter(outputs))
        return WorldState.from_mapping(predicted)

    def candidate_count(self, trigger: str, variable: str) -> int:
        self._ensure_trigger(trigger)
        if variable not in self.variables:
            raise KeyError(f"unknown output variable: {variable}")
        return len(self._hypotheses[trigger][variable])

    def observation_count(self, trigger: str) -> int:
        self._ensure_trigger(trigger)
        return len(self._observations[trigger])
