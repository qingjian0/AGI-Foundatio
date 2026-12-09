from __future__ import annotations

import pytest

from agi_ai.observation_model import (
    HistoryLookupModel,
    ObservationBeliefTracker,
    ObservationHistory,
    ObservationLookupModel,
)
from agi_ai.world_model import GridWorld, Observation, WorldSpec, WorldState


def obs(position: tuple[int, int], cells: tuple[int, ...] = (0,)) -> Observation:
    return Observation(position, cells, False, 0)


def test_history_reset_and_update_are_agent_visible_only() -> None:
    history = ObservationHistory(max_length=3)
    first = obs((0, 0))
    second = obs((1, 0))
    history.reset(first)
    history.update("RIGHT", second, -0.01, False)

    assert history.current.observation == second
    assert history.current.previous_action == "RIGHT"
    assert len(history.snapshot()) == 2
    assert not hasattr(history.current, "hidden_phase")
    assert not hasattr(history.current, "world_state")

    history.reset(first)
    assert history.snapshot() == (history.current,)
    assert history.current.previous_action is None


def test_history_is_bounded_and_requires_reset() -> None:
    history = ObservationHistory(max_length=2)
    with pytest.raises(RuntimeError, match="reset"):
        history.update("RIGHT", obs((1, 0)), 0.0, False)

    history.reset(obs((0, 0)))
    history.update("RIGHT", obs((1, 0)), 0.0, False)
    history.update("RIGHT", obs((2, 0)), 0.0, False)
    assert len(history.snapshot()) == 2
    assert history.current.observation.position == (2, 0)


def test_observation_lookup_learns_action_conditioned_predictions() -> None:
    start = obs((0, 0))
    right = obs((1, 0))
    left = obs((0, 0), (1,))
    model = ObservationLookupModel()

    assert model.predict(start, "RIGHT") is None
    model.update(start, "RIGHT", right)
    model.update(start, "RIGHT", right)
    model.update(start, "RIGHT", left)

    prediction = model.predict(start, "RIGHT")
    assert prediction is not None
    assert prediction.observation == right
    assert prediction.visits == 3
    assert prediction.confidence == pytest.approx(2 / 3)
    assert model.transition_count() == 3


def test_lookup_can_predict_from_agent_history() -> None:
    start = obs((0, 0))
    target = obs((1, 0))
    history = ObservationHistory()
    history.reset(start)
    model = ObservationLookupModel()
    model.update(start, "RIGHT", target)

    prediction = model.predict_from_history(history, "RIGHT")
    assert prediction is not None
    assert prediction.observation == target


def test_lookup_does_not_mix_actions() -> None:
    start = obs((0, 0))
    model = ObservationLookupModel()
    model.update(start, "LEFT", obs((0, 0), (1,)))
    assert model.predict(start, "RIGHT") is None


def test_history_lookup_disambiguates_identical_current_observations() -> None:
    aliased_observation = obs((2, 2))
    left_target = obs((3, 2), (1,))
    right_target = obs((3, 2), (2,))

    left_history = ObservationHistory()
    left_history.reset(obs((1, 2)))
    left_history.update("RIGHT", aliased_observation, -0.01, False)

    right_history = ObservationHistory()
    right_history.reset(obs((2, 1)))
    right_history.update("DOWN", aliased_observation, -0.01, False)

    assert left_history.current.observation == right_history.current.observation

    model = HistoryLookupModel()
    model.update(left_history.snapshot(), "RIGHT", left_target)
    model.update(right_history.snapshot(), "RIGHT", right_target)

    left_prediction = model.predict_from_history(left_history, "RIGHT")
    right_prediction = model.predict_from_history(right_history, "RIGHT")

    assert left_prediction is not None
    assert right_prediction is not None
    assert left_prediction.observation == left_target
    assert right_prediction.observation == right_target


def test_belief_tracker_default_uses_history_conditioned_lookup() -> None:
    start = obs((0, 0))
    target = obs((1, 0))
    tracker = ObservationBeliefTracker()
    tracker.reset(start)
    assert isinstance(tracker.model, HistoryLookupModel)
    tracker.model.update(tracker.snapshot(), "RIGHT", target)

    prediction = tracker.predict("RIGHT")
    assert prediction is not None
    assert prediction.observation == target

    tracker.update("RIGHT", target, -0.01, False)
    snapshot = tracker.snapshot()
    assert len(snapshot) == 2
    assert snapshot[-1].observation == target


def test_belief_tracker_disambiguates_same_observation_from_history() -> None:
    aliased = obs((2, 2))
    target_a = obs((3, 2), (1,))
    target_b = obs((3, 2), (2,))

    tracker_a = ObservationBeliefTracker()
    tracker_a.reset(obs((1, 2)))
    tracker_a.update("RIGHT", aliased, -0.01, False)

    tracker_b = ObservationBeliefTracker()
    tracker_b.reset(obs((2, 1)))
    tracker_b.update("DOWN", aliased, -0.01, False)

    assert tracker_a.history.current.observation == tracker_b.history.current.observation
    assert tracker_a.snapshot() != tracker_b.snapshot()

    tracker_a.model.update(tracker_a.snapshot(), "RIGHT", target_a)
    tracker_b.model.update(tracker_b.snapshot(), "RIGHT", target_b)

    prediction_a = tracker_a.predict("RIGHT")
    prediction_b = tracker_b.predict("RIGHT")
    assert prediction_a is not None and prediction_a.observation == target_a
    assert prediction_b is not None and prediction_b.observation == target_b


def test_hidden_phase_creates_state_aliasing_under_identical_observation() -> None:
    world = GridWorld(
        WorldSpec(
            width=6,
            height=6,
            goal_position=(5, 5),
            moving_obstacle_path=((2, 1), (4, 4)),
        ),
        observation_radius=0,
    )
    phase_zero = WorldState(1, 1, phase=0)
    phase_one = WorldState(1, 1, phase=1)

    assert world.observe(phase_zero) == world.observe(phase_one)
    blocked = world.step(phase_zero, "RIGHT")
    clear = world.step(phase_one, "RIGHT")
    assert blocked.next_state.position == (1, 1)
    assert clear.next_state.position == (2, 1)
