from __future__ import annotations

import pytest

from agi_ai.world_model import (
    ACTIONS,
    GridWorld,
    TabularWorldModel,
    WorldSpec,
    WorldState,
    evaluate_transition_model,
    random_rollout,
)


def test_key_unlocks_door_and_goal_terminates_episode() -> None:
    spec = WorldSpec(
        width=4,
        height=2,
        key_position=(1, 0),
        door_position=(2, 0),
        goal_position=(3, 0),
    )
    world = GridWorld(spec)
    state = world.initial_state((0, 0))

    first = world.step(state, "RIGHT")
    assert first.next_state.key_collected
    blocked = world.step(first.next_state, "RIGHT")
    assert blocked.next_state.position == (2, 0)
    final = world.step(blocked.next_state, "RIGHT")
    assert final.done
    assert final.reward == 1.0


def test_terminal_goal_state_is_absorbing() -> None:
    world = GridWorld(WorldSpec(width=3, height=2, goal_position=(2, 0)))
    state = world.initial_state((1, 0))
    reached = world.step(state, "RIGHT")
    assert reached.done
    after_terminal = world.step(reached.next_state, "DOWN")
    assert after_terminal.done
    assert after_terminal.next_state == reached.next_state
    assert after_terminal.reward == 0.0


def test_dynamic_obstacle_changes_with_world_phase() -> None:
    spec = WorldSpec(
        width=4,
        height=3,
        goal_position=(3, 2),
        moving_obstacle_path=((2, 0), (1, 0)),
    )
    world = GridWorld(spec)
    state = world.initial_state((0, 0))
    transition = world.step(state, "RIGHT")
    assert transition.next_state.position == (0, 0)
    assert transition.next_state.phase == 1
    assert transition.observation.local_cells[5] == 2


def test_observation_is_local_and_does_not_expose_full_map() -> None:
    spec = WorldSpec(
        width=6,
        height=6,
        static_obstacles=frozenset({(5, 5)}),
        goal_position=(5, 4),
    )
    observation = GridWorld(spec, observation_radius=1).observe(
        WorldState(0, 0)
    )
    assert len(observation.local_cells) == 9
    assert 1 in observation.local_cells  # out-of-bounds cells are visible
    assert 5 not in observation.local_cells  # distant goal is hidden


def test_tabular_model_learns_deterministic_transitions_and_confidence() -> None:
    world = GridWorld(WorldSpec(width=3, height=3, goal_position=(2, 2)))
    state = world.initial_state((1, 1))
    transition = world.step(state, "RIGHT")
    model = TabularWorldModel()

    assert model.predict(state, "RIGHT") is None
    assert model.uncertainty(state, "RIGHT") == 1.0
    model.update(transition)
    model.update(transition)
    prediction = model.predict(state, "RIGHT")

    assert prediction is not None
    assert prediction.next_state == transition.next_state
    assert prediction.confidence == 1.0
    assert prediction.visits == 2
    assert model.transition_count() == 2


def test_exploration_prefers_least_observed_action() -> None:
    world = GridWorld(WorldSpec(width=3, height=3, goal_position=(2, 2)))
    state = world.initial_state()
    model = TabularWorldModel()
    transition = world.step(state, "RIGHT")
    model.update(transition)
    assert model.choose_exploration_action(state, ("RIGHT", "WAIT")) == "WAIT"


def test_model_based_planner_uses_learned_transitions() -> None:
    world = GridWorld(WorldSpec(width=3, height=2, goal_position=(2, 0)))
    model = TabularWorldModel()
    for x in range(3):
        for y in range(2):
            state = WorldState(x, y)
            for action in ACTIONS:
                model.update(world.step(state, action))

    start = world.initial_state((0, 0))
    plan = model.plan(start, (2, 0))
    assert plan == ["RIGHT", "RIGHT"]


def test_random_rollout_is_seeded_and_bounded() -> None:
    world = GridWorld(WorldSpec(width=4, height=4, goal_position=(3, 3)))
    start = world.initial_state()
    first = random_rollout(world, start, steps=12, seed=4)
    second = random_rollout(world, start, steps=12, seed=4)
    assert first == second
    assert len(first) <= 12


def test_invalid_world_geometry_is_rejected() -> None:
    with pytest.raises(ValueError, match="inside"):
        WorldSpec(width=3, height=3, goal_position=(3, 3))



def test_transition_evaluation_separates_coverage_from_accuracy() -> None:
    world = GridWorld(WorldSpec(width=3, height=3, goal_position=(2, 2)))
    start = world.initial_state((1, 1))
    observed = world.step(start, "RIGHT")
    unseen = world.step(start, "LEFT")
    model = TabularWorldModel()
    model.update(observed)

    metrics = evaluate_transition_model(model, [observed, unseen])
    assert metrics["examples"] == 2
    assert metrics["known_predictions"] == 1
    assert metrics["coverage"] == 0.5
    assert metrics["accuracy_on_known"] == 1.0
    assert metrics["mean_confidence_on_known"] == 1.0


def test_transition_evaluation_rejects_empty_holdout() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_transition_model(TabularWorldModel(), [])
