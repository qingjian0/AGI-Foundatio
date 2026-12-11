from agi_ai.compositional_world import (
    CompositionalWorldEnv,
    Mechanism,
    WorldState,
    counterfactual_pair,
)


def make_env() -> CompositionalWorldEnv:
    return CompositionalWorldEnv(
        variables=("key_owned", "at_door", "door_open", "power_on", "alarm_on"),
        mechanisms=(
            Mechanism("approach_door", "move_to_door", (), (("at_door", True),)),
            Mechanism(
                "unlock_door",
                "open_door",
                (("key_owned", True), ("at_door", True)),
                (("door_open", True),),
                stratum="environment",
            ),
            Mechanism(
                "powered_alarm",
                "power_failure",
                (("power_on", True),),
                (("power_on", False), ("alarm_on", True)),
                stratum="instance",
            ),
        ),
    )


def test_composes_reusable_mechanisms_across_actions() -> None:
    env = make_env()
    initial = WorldState.from_mapping(
        {
            "key_owned": True,
            "at_door": False,
            "door_open": False,
            "power_on": True,
            "alarm_on": False,
        }
    )
    moved = env.step(initial, "move_to_door")
    opened = env.step(moved.after, "open_door")

    assert moved.after.get("at_door") is True
    assert opened.after.get("door_open") is True
    assert opened.applied_mechanisms == ("unlock_door",)


def test_counterfactual_pair_uses_identical_initial_state() -> None:
    env = make_env()
    initial = WorldState.from_mapping(
        {
            "key_owned": True,
            "at_door": True,
            "door_open": False,
            "power_on": True,
            "alarm_on": False,
        }
    )
    open_result, wait_result = counterfactual_pair(env, initial, "open_door", "wait")

    assert open_result.before == wait_result.before == initial
    assert open_result.after.get("door_open") is True
    assert wait_result.after.get("door_open") is False


def test_exogenous_event_is_separate_from_agent_action() -> None:
    env = make_env()
    initial = WorldState.from_mapping(
        {
            "key_owned": False,
            "at_door": False,
            "door_open": False,
            "power_on": True,
            "alarm_on": False,
        }
    )
    result = env.step(initial, "wait", exogenous_events=("power_failure",))

    assert result.action == "wait"
    assert result.after.get("power_on") is False
    assert result.after.get("alarm_on") is True
    assert result.applied_mechanisms == ("powered_alarm",)


def test_unknown_variables_are_rejected() -> None:
    try:
        CompositionalWorldEnv(
            variables=("x",),
            mechanisms=(Mechanism("bad", "act", (), (("missing", True),)),),
        )
    except ValueError as exc:
        assert "unknown variables" in str(exc)
    else:
        raise AssertionError("unknown variables must be rejected")


def test_conflicting_enabled_mechanisms_are_rejected() -> None:
    env = CompositionalWorldEnv(
        variables=("x",),
        mechanisms=(
            Mechanism("set_true", "act", (), (("x", True),)),
            Mechanism("set_false", "act", (), (("x", False),)),
        ),
    )
    state = WorldState.from_mapping({"x": False})
    try:
        env.step(state, "act")
    except ValueError as exc:
        assert "conflicting enabled mechanisms" in str(exc)
    else:
        raise AssertionError("conflicting writes must be rejected")


def test_identical_counterfactual_actions_are_rejected() -> None:
    env = make_env()
    state = WorldState.from_mapping(
        {
            "key_owned": False,
            "at_door": False,
            "door_open": False,
            "power_on": True,
            "alarm_on": False,
        }
    )
    try:
        counterfactual_pair(env, state, "wait", "wait")
    except ValueError as exc:
        assert "must differ" in str(exc)
    else:
        raise AssertionError("identical actions must be rejected")
