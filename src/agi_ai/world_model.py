"""Executable partially observable grid world and tabular transition-model baseline."""
from __future__ import annotations

import random
from collections import Counter, deque
from dataclasses import dataclass
from typing import TypeAlias

Coordinate: TypeAlias = tuple[int, int]

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "WAIT")
_ACTION_DELTA: dict[str, Coordinate] = {
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
    "WAIT": (0, 0),
}


@dataclass(frozen=True)
class WorldSpec:
    width: int
    height: int
    static_obstacles: frozenset[Coordinate] = frozenset()
    key_position: Coordinate | None = None
    door_position: Coordinate | None = None
    goal_position: Coordinate = (0, 0)
    moving_obstacle_path: tuple[Coordinate, ...] = ()

    def __post_init__(self) -> None:
        if self.width < 2 or self.height < 2:
            raise ValueError("world dimensions must both be at least 2")
        cells = set(self.static_obstacles)
        cells.add(self.goal_position)
        if self.key_position is not None:
            cells.add(self.key_position)
        if self.door_position is not None:
            cells.add(self.door_position)
        cells.update(self.moving_obstacle_path)
        if any(not self.in_bounds(cell) for cell in cells):
            raise ValueError("all world objects must be inside the world")
        if self.goal_position in self.static_obstacles:
            raise ValueError("goal cannot be a static obstacle")

    def in_bounds(self, cell: Coordinate) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    @property
    def period(self) -> int:
        return max(1, len(self.moving_obstacle_path))


@dataclass(frozen=True)
class WorldState:
    x: int
    y: int
    phase: int = 0
    key_collected: bool = False

    @property
    def position(self) -> Coordinate:
        return (self.x, self.y)


@dataclass(frozen=True)
class Observation:
    position: Coordinate
    local_cells: tuple[int, ...]
    key_collected: bool
    radius: int


@dataclass(frozen=True)
class Transition:
    previous: WorldState
    action: str
    next_state: WorldState
    observation: Observation
    reward: float
    done: bool


@dataclass(frozen=True)
class ModelPrediction:
    next_state: WorldState
    confidence: float
    visits: int


class GridWorld:
    """Deterministic world with a local observation window and hidden global map."""

    def __init__(self, spec: WorldSpec, *, observation_radius: int = 1) -> None:
        if observation_radius < 0:
            raise ValueError("observation_radius must be non-negative")
        self.spec = spec
        self.observation_radius = observation_radius

    def initial_state(self, position: Coordinate = (0, 0)) -> WorldState:
        if not self.spec.in_bounds(position):
            raise ValueError("initial position is outside the world")
        if position in self.spec.static_obstacles:
            raise ValueError("initial position cannot be an obstacle")
        key_collected = position == self.spec.key_position
        return WorldState(position[0], position[1], 0, key_collected)

    def _moving_obstacle(self, phase: int) -> Coordinate | None:
        if not self.spec.moving_obstacle_path:
            return None
        return self.spec.moving_obstacle_path[phase % self.spec.period]

    def observe(self, state: WorldState) -> Observation:
        cells = []
        radius = self.observation_radius
        moving = self._moving_obstacle(state.phase)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                cell = (state.x + dx, state.y + dy)
                if not self.spec.in_bounds(cell) or cell in self.spec.static_obstacles:
                    tile = 1
                elif cell == moving:
                    tile = 2
                elif cell == self.spec.door_position and not state.key_collected:
                    tile = 3
                elif cell == self.spec.key_position and not state.key_collected:
                    tile = 4
                elif cell == self.spec.goal_position:
                    tile = 5
                else:
                    tile = 0
                cells.append(tile)
        return Observation(
            position=state.position,
            local_cells=tuple(cells),
            key_collected=state.key_collected,
            radius=radius,
        )

    def step(self, state: WorldState, action: str) -> Transition:
        if action not in _ACTION_DELTA:
            raise ValueError(f"unsupported action: {action}")
        # Terminal states are absorbing: once the goal is reached, later calls
        # cannot move the agent out of the goal or advance the world phase.
        if state.position == self.spec.goal_position:
            return Transition(
                previous=state,
                action=action,
                next_state=state,
                observation=self.observe(state),
                reward=0.0,
                done=True,
            )
        if not self.spec.in_bounds(state.position):
            raise ValueError("state position is outside the world")
        dx, dy = _ACTION_DELTA[action]
        candidate = (state.x + dx, state.y + dy)
        next_phase = (state.phase + 1) % self.spec.period
        blocked = (
            not self.spec.in_bounds(candidate)
            or candidate in self.spec.static_obstacles
            or (
                candidate == self.spec.door_position
                and not state.key_collected
            )
            or candidate == self._moving_obstacle(next_phase)
        )
        position = state.position if blocked else candidate
        key_collected = state.key_collected or position == self.spec.key_position
        next_state = WorldState(
            position[0],
            position[1],
            next_phase,
            key_collected,
        )
        done = position == self.spec.goal_position
        reward = 1.0 if done else -0.01
        return Transition(
            previous=state,
            action=action,
            next_state=next_state,
            observation=self.observe(next_state),
            reward=reward,
            done=done,
        )


class TabularWorldModel:
    """Empirical state/action transition model with uncertainty and model-based BFS."""

    def __init__(self) -> None:
        self._counts: dict[tuple[WorldState, str], Counter[WorldState]] = {}
        self._visits: Counter[tuple[WorldState, str]] = Counter()

    def update(self, transition: Transition) -> None:
        key = (transition.previous, transition.action)
        self._counts.setdefault(key, Counter())[transition.next_state] += 1
        self._visits[key] += 1

    def observe_rollout(self, transitions: list[Transition]) -> None:
        for transition in transitions:
            self.update(transition)

    def predict(self, state: WorldState, action: str) -> ModelPrediction | None:
        key = (state, action)
        counts = self._counts.get(key)
        if not counts:
            return None
        next_state, count = counts.most_common(1)[0]
        visits = self._visits[key]
        return ModelPrediction(next_state, count / visits, visits)

    def uncertainty(self, state: WorldState, action: str) -> float:
        prediction = self.predict(state, action)
        return 1.0 if prediction is None else 1.0 - prediction.confidence

    def choose_exploration_action(
        self,
        state: WorldState,
        actions: tuple[str, ...] = ACTIONS,
    ) -> str:
        """Choose the least-observed action; ties follow the supplied action order."""
        return min(actions, key=lambda action: self._visits[(state, action)])

    def plan(
        self,
        start: WorldState,
        goal: Coordinate,
        *,
        actions: tuple[str, ...] = ACTIONS,
        max_depth: int = 128,
    ) -> list[str] | None:
        """Find the shortest route through known model transitions only."""
        queue = deque([(start, [])])
        visited = {start}
        while queue:
            state, path = queue.popleft()
            if state.position == goal:
                return path
            if len(path) >= max_depth:
                continue
            for action in actions:
                prediction = self.predict(state, action)
                if prediction is None:
                    continue
                next_state = prediction.next_state
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, [*path, action]))
        return None

    def state_action_count(self) -> int:
        return len(self._visits)

    def transition_count(self) -> int:
        return sum(self._visits.values())


def evaluate_transition_model(
    model: TabularWorldModel,
    transitions: list[Transition],
) -> dict[str, float | int]:
    """Measure held-out one-step prediction accuracy and model coverage."""
    if not transitions:
        raise ValueError("transitions must be non-empty")
    known = 0
    correct = 0
    confidence_sum = 0.0
    for transition in transitions:
        prediction = model.predict(transition.previous, transition.action)
        if prediction is None:
            continue
        known += 1
        correct += int(prediction.next_state == transition.next_state)
        confidence_sum += prediction.confidence
    return {
        "examples": len(transitions),
        "known_predictions": known,
        "coverage": known / len(transitions),
        "accuracy_on_known": correct / known if known else 0.0,
        "mean_confidence_on_known": confidence_sum / known if known else 0.0,
    }


def random_rollout(
    world: GridWorld,
    start: WorldState,
    *,
    steps: int,
    seed: int = 0,
) -> list[Transition]:
    if steps < 1:
        raise ValueError("steps must be positive")
    rng = random.Random(seed)
    state = start
    transitions = []
    for _ in range(steps):
        action = rng.choice(ACTIONS)
        transition = world.step(state, action)
        transitions.append(transition)
        state = transition.next_state
        if transition.done:
            break
    return transitions
