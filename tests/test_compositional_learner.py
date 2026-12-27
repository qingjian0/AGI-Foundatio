from agi_ai.compositional_learner import OnlineMechanismLearner
from agi_ai.compositional_world import WorldState


def state(**values: bool) -> WorldState:
    return WorldState.from_mapping(values)


def test_learner_identifies_local_action_mechanism_and_generalizes() -> None:
    learner = OnlineMechanismLearner(
        ("key_owned", "at_door", "door_open", "power_on")
    )
    samples = [
        (
            state(key_owned=True, at_door=True, door_open=False, power_on=True),
            state(key_owned=True, at_door=True, door_open=True, power_on=True),
        ),
        (
            state(key_owned=True, at_door=True, door_open=False, power_on=False),
            state(key_owned=True, at_door=True, door_open=True, power_on=False),
        ),
        (
            state(key_owned=False, at_door=True, door_open=False, power_on=True),
            state(key_owned=False, at_door=True, door_open=False, power_on=True),
        ),
        (
            state(key_owned=True, at_door=False, door_open=False, power_on=True),
            state(key_owned=True, at_door=False, door_open=False, power_on=True),
        ),
    ]
    for before, after in samples:
        learner.observe(before, "open_door", after)

    query = state(
        key_owned=True,
        at_door=True,
        door_open=False,
        power_on=True,
    )
    prediction = learner.predict(query, "open_door")
    assert prediction is not None
    assert prediction.get("door_open") is True
    assert prediction.get("power_on") is True


def test_learner_prefers_explicit_persistence_until_evidence_requires_change() -> None:
    learner = OnlineMechanismLearner(("x", "y"), prefer_simple=True)
    before = state(x=False, y=False)
    after = state(x=False, y=False)
    learner.observe(before, "wait", after)

    query = state(x=True, y=False)
    prediction = learner.predict(query, "wait")
    assert prediction is not None
    assert prediction.get("y") is False


def test_learner_separates_triggers() -> None:
    learner = OnlineMechanismLearner(("door_open", "power_on"))
    before = state(door_open=False, power_on=True)
    opened = state(door_open=True, power_on=True)
    failed = state(door_open=False, power_on=False)
    learner.observe(before, "open_door", opened)
    learner.observe(before, "power_failure", failed)

    assert learner.observation_count("open_door") == 1
    assert learner.observation_count("power_failure") == 1
    open_prediction = learner.predict(before, "open_door")
    failure_prediction = learner.predict(before, "power_failure")
    assert open_prediction is not None
    assert failure_prediction is not None
    assert open_prediction.get("door_open") is True
    assert open_prediction.get("power_on") is True
    assert failure_prediction.get("door_open") is False
    assert failure_prediction.get("power_on") is False


def test_learner_rejects_mismatched_state_schema() -> None:
    learner = OnlineMechanismLearner(("x", "y"))
    try:
        learner.observe(state(x=False), "act", state(x=True))
    except ValueError as exc:
        assert "schema" in str(exc)
    else:
        raise AssertionError("mismatched schemas must be rejected")


def test_learner_can_learn_false_effect_instead_of_overfitting_persistence() -> None:
    learner = OnlineMechanismLearner(("alarm_on", "door_open", "key_owned"), prefer_simple=True)
    samples = [
        (
            state(alarm_on=True, door_open=True, key_owned=False),
            state(alarm_on=True, door_open=False, key_owned=False),
        ),
        (
            state(alarm_on=False, door_open=True, key_owned=False),
            state(alarm_on=False, door_open=True, key_owned=False),
        ),
        (
            state(alarm_on=True, door_open=False, key_owned=True),
            state(alarm_on=True, door_open=False, key_owned=True),
        ),
    ]
    for before, after in samples:
        learner.observe(before, "alarm_event", after)

    query = state(alarm_on=True, door_open=True, key_owned=True)
    prediction = learner.predict(query, "alarm_event")
    assert prediction is not None
    assert prediction.get("door_open") is False


def test_learner_keeps_ambiguous_prediction_abstained() -> None:
    learner = OnlineMechanismLearner(("x", "y"))
    before = state(x=False, y=False)
    after = state(x=False, y=False)
    learner.observe(before, "wait", after)

    query = state(x=True, y=False)
    assert learner.predict(query, "wait") is None
