# ruff: noqa: I001
from agi_ai.compositional_learner import OnlineMechanismLearner
from agi_ai.compositional_world import (
    CompositionalWorldEnv,
    Mechanism,
    WorldState,
)


VARIABLES = ("key_owned", "at_door", "door_open", "alarm_on")


def make_env() -> CompositionalWorldEnv:
    return CompositionalWorldEnv(
        variables=VARIABLES,
        mechanisms=(
            Mechanism(
                "unlock",
                "open_door",
                (("key_owned", True), ("at_door", True)),
                (("door_open", True),),
            ),
            Mechanism("take_key", "take_key", (), (("key_owned", True),)),
            Mechanism("approach_door", "approach_door", (), (("at_door", True),)),
        ),
    )


def state(*, key: bool, at_door: bool, door_open: bool = False) -> WorldState:
    return WorldState.from_mapping(
        {
            "key_owned": key,
            "at_door": at_door,
            "door_open": door_open,
            "alarm_on": False,
        }
    )


def test_learns_conjunctive_mechanism_from_interaction_records() -> None:
    env = make_env()
    learner = OnlineMechanismLearner(VARIABLES)
    initial_candidates = learner.candidate_count("open_door", "door_open")

    for key in (False, True):
        for at_door in (False, True):
            before = state(key=key, at_door=at_door)
            after = env.step(before, "open_door").after
            learner.observe(before, "open_door", after)

    query = state(key=True, at_door=True)
    prediction = learner.predict(query, "open_door")

    assert prediction is not None
    assert prediction.get("door_open") is True
    assert learner.observation_count("open_door") == 4
    assert learner.candidate_count("open_door", "door_open") > 0
    assert learner.candidate_count("open_door", "door_open") < initial_candidates


def test_reuses_learned_mechanism_after_unseen_action_sequence() -> None:
    env = make_env()
    learner = OnlineMechanismLearner(VARIABLES)

    # Learn the open_door mechanism from independent pre-state samples.
    for key in (False, True):
        for at_door in (False, True):
            before = state(key=key, at_door=at_door)
            after = env.step(before, "open_door").after
            learner.observe(before, "open_door", after)

    # The action sequence itself is not used as training data for open_door.
    initial = state(key=False, at_door=False)
    took_key = env.step(initial, "take_key").after
    approached = env.step(took_key, "approach_door").after
    assert approached.get("key_owned") is True
    assert approached.get("at_door") is True

    prediction = learner.predict(approached, "open_door")
    actual = env.step(approached, "open_door").after

    assert prediction == actual
    assert prediction is not None
    assert prediction.get("door_open") is True


def test_unseen_trigger_abstains() -> None:
    learner = OnlineMechanismLearner(VARIABLES)
    query = state(key=True, at_door=True)

    assert learner.predict(query, "unseen_action") is None


def test_inconsistent_transition_does_not_emit_unsupported_prediction() -> None:
    learner = OnlineMechanismLearner(VARIABLES)
    before = state(key=True, at_door=True)
    changed = before.updated({"door_open": True})

    learner.observe(before, "open_door", changed)
    learner.observe(before, "open_door", before)

    assert learner.predict(before, "open_door") is None
