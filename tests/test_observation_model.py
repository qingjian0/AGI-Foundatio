from __future__ import annotations

import pytest

from agi_ai.observation_model import ObservationHistory, ObservationLookupModel
from agi_ai.world_model import Observation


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


def test_belief_tracker_exposes_reset_update_predict_snapshot_api() -> None:
    from agi_ai.observation_model import ObservationBeliefTracker

    start = obs((0, 0))
    target = obs((1, 0))
    tracker = ObservationBeliefTracker()
    tracker.model.update(start, "RIGHT", target)
    tracker.reset(start)

    prediction = tracker.predict("RIGHT")
    assert prediction is not None
    assert prediction.observation == target

    tracker.update("RIGHT", target, -0.01, False)
    snapshot = tracker.snapshot()
    assert len(snapshot) == 2
    assert snapshot[-1].observation == target
