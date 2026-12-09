"""Composable discrete world dynamics for the UAGI-020 benchmark.

This module is a deterministic simulator/data generator, not a learned world model.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class WorldState:
    """Immutable, typed-by-schema Boolean world state."""

    values: tuple[tuple[str, bool], ...]

    @classmethod
    def from_mapping(cls, values: Mapping[str, bool]) -> WorldState:
        if not values:
            raise ValueError("world state must contain at least one variable")
        if any(not isinstance(value, bool) for value in values.values()):
            raise ValueError("world-state values must be bool")
        return cls(tuple(sorted(values.items())))

    def as_dict(self) -> dict[str, bool]:
        return dict(self.values)

    def get(self, name: str) -> bool:
        try:
            return dict(self.values)[name]
        except KeyError as exc:
            raise KeyError(f"unknown world-state variable: {name}") from exc

    def updated(self, effects: Mapping[str, bool]) -> WorldState:
        values = self.as_dict()
        unknown = set(effects) - set(values)
        if unknown:
            raise ValueError(f"effects reference unknown variables: {sorted(unknown)}")
        if any(not isinstance(value, bool) for value in effects.values()):
            raise ValueError("effect values must be bool")
        values.update(effects)
        return WorldState.from_mapping(values)


@dataclass(frozen=True)
class Mechanism:
    """A reusable local transition rule activated by an action or event."""

    name: str
    trigger: str
    requires: tuple[tuple[str, bool], ...]
    effects: tuple[tuple[str, bool], ...]
    stratum: str = "environment"

    def __post_init__(self) -> None:
        if not self.name or not self.trigger:
            raise ValueError("mechanism name and trigger must be non-empty")
        if len(dict(self.requires)) != len(self.requires):
            raise ValueError(f"duplicate precondition in mechanism {self.name}")
        if len(dict(self.effects)) != len(self.effects):
            raise ValueError(f"duplicate effect in mechanism {self.name}")
        if any(not isinstance(value, bool) for _, value in self.requires + self.effects):
            raise ValueError("mechanism conditions and effects must be bool")


@dataclass(frozen=True)
class WorldTransition:
    """One transition plus the mechanisms that contributed to it."""

    before: WorldState
    action: str
    exogenous_events: tuple[str, ...]
    after: WorldState
    applied_mechanisms: tuple[str, ...]


class CompositionalWorldEnv:
    """Apply reusable local mechanisms without exposing hidden task labels."""

    def __init__(
        self,
        variables: tuple[str, ...],
        mechanisms: tuple[Mechanism, ...],
        family_id: str = "compositional-world-v1",
    ) -> None:
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("variables must be non-empty and unique")
        if len({rule.name for rule in mechanisms}) != len(mechanisms):
            raise ValueError("mechanism names must be unique")
        known = set(variables)
        for rule in mechanisms:
            referenced = {name for name, _ in rule.requires + rule.effects}
            unknown = referenced - known
            if unknown:
                raise ValueError(
                    f"mechanism {rule.name} references unknown variables: {sorted(unknown)}"
                )
        self.variables = variables
        self._mechanisms = mechanisms
        self.family_id = family_id

    def step(
        self,
        state: WorldState,
        action: str,
        exogenous_events: tuple[str, ...] = (),
    ) -> WorldTransition:
        """Apply all enabled action/event mechanisms simultaneously."""
        if not action:
            raise ValueError("action must be non-empty")
        if (
            tuple(name for name, _ in state.values) != tuple(sorted(self.variables))
            and set(state.as_dict()) != set(self.variables)
        ):
            raise ValueError("state schema does not match environment variables")

        triggers = {action, *exogenous_events}
        initial = state.as_dict()
        effects: dict[str, bool] = {}
        applied: list[str] = []
        for rule in self._mechanisms:
            if rule.trigger not in triggers:
                continue
            if not all(initial[name] == value for name, value in rule.requires):
                continue
            for name, value in rule.effects:
                if name in effects and effects[name] != value:
                    raise ValueError(
                        f"conflicting enabled mechanisms write {name!r} differently"
                    )
                effects[name] = value
            applied.append(rule.name)

        return WorldTransition(
            before=state,
            action=action,
            exogenous_events=tuple(exogenous_events),
            after=state.updated(effects),
            applied_mechanisms=tuple(applied),
        )


def counterfactual_pair(
    env: CompositionalWorldEnv,
    state: WorldState,
    action_a: str,
    action_b: str,
) -> tuple[WorldTransition, WorldTransition]:
    """Run two actions from the identical initial state."""
    if action_a == action_b:
        raise ValueError("counterfactual actions must differ")
    return env.step(state, action_a), env.step(state, action_b)
