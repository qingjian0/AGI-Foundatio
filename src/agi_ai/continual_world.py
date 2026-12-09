"""A tiny falsifiable online world-model benchmark.

This is a symbolic hypothesis-learning baseline, not a neural world model or AGI.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Literal

Rule = Literal["AND", "OR", "XOR"]
RULES: tuple[Rule, ...] = ("AND", "OR", "XOR")
INPUTS: tuple[tuple[int, int], ...] = tuple(product((0, 1), repeat=2))


def apply_rule(rule: Rule, state: int, action: int) -> int:
    """Apply one hidden deterministic binary transition rule."""
    if state not in (0, 1) or action not in (0, 1):
        raise ValueError("state and action must be binary")
    if rule == "AND":
        return state & action
    if rule == "OR":
        return state | action
    if rule == "XOR":
        return state ^ action
    raise ValueError(f"unsupported rule: {rule}")


@dataclass(frozen=True)
class Transition:
    state: int
    action: int
    next_state: int


class BooleanDynamicsEnv:
    """Environment exposes transitions but never exposes its generating rule."""

    def __init__(self, rule: Rule, family_id: str = "binary-dynamics") -> None:
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        self.__rule = rule
        self.family_id = family_id

    def step(self, state: int, action: int) -> Transition:
        return Transition(state, action, apply_rule(self.__rule, state, action))


class OnlineBooleanWorldModel:
    """Maintains and updates a version space of candidate transition laws.

    If a new observation contradicts every current hypothesis, the model records
    a drift event and restarts the version space from the new observation.
    """

    def __init__(self) -> None:
        self._hypotheses: dict[str, set[Rule]] = {}
        self._observations: dict[str, dict[tuple[int, int], int]] = {}
        self._drift_events: dict[str, int] = {}

    def _ensure_family(self, family_id: str) -> None:
        self._hypotheses.setdefault(family_id, set(RULES))
        self._observations.setdefault(family_id, {})
        self._drift_events.setdefault(family_id, 0)

    def observe(self, family_id: str, state: int, action: int, next_state: int) -> bool:
        """Incorporate one transition; return True when a rule shift is detected."""
        if state not in (0, 1) or action not in (0, 1) or next_state not in (0, 1):
            raise ValueError("all transition values must be binary")
        self._ensure_family(family_id)
        key = (state, action)
        prior = self._observations[family_id]
        if key in prior and prior[key] != next_state:
            self._drift_events[family_id] += 1
            prior.clear()
            self._hypotheses[family_id] = set(RULES)

        candidates = {
            rule for rule in self._hypotheses[family_id]
            if apply_rule(rule, state, action) == next_state
        }
        drifted = not candidates
        if drifted:
            self._drift_events[family_id] += 1
            prior.clear()
            self._hypotheses[family_id] = set(RULES)
            candidates = {
                rule for rule in RULES
                if apply_rule(rule, state, action) == next_state
            }
        self._hypotheses[family_id] = candidates
        prior[key] = next_state
        return drifted

    def predict(self, family_id: str, state: int, action: int) -> int | None:
        """Return a prediction only if every remaining hypothesis agrees."""
        self._ensure_family(family_id)
        outputs = {
            apply_rule(rule, state, action) for rule in self._hypotheses[family_id]
        }
        return next(iter(outputs)) if len(outputs) == 1 else None

    def select_probe(self, family_id: str) -> tuple[int, int] | None:
        """Choose an unseen input that most evenly splits current hypotheses."""
        self._ensure_family(family_id)
        seen = self._observations[family_id]
        candidates = self._hypotheses[family_id]
        scored: list[tuple[int, tuple[int, int]]] = []
        for pair in INPUTS:
            if pair in seen:
                continue
            zeros = sum(apply_rule(rule, *pair) == 0 for rule in candidates)
            ones = len(candidates) - zeros
            scored.append((min(zeros, ones), pair))
        if not scored:
            return None
        best_score = max(score for score, _ in scored)
        return min(pair for score, pair in scored if score == best_score)

    def candidate_rules(self, family_id: str) -> tuple[Rule, ...]:
        self._ensure_family(family_id)
        return tuple(rule for rule in RULES if rule in self._hypotheses[family_id])

    def drift_count(self, family_id: str) -> int:
        self._ensure_family(family_id)
        return self._drift_events[family_id]

    def observation_count(self, family_id: str) -> int:
        self._ensure_family(family_id)
        return len(self._observations[family_id])
