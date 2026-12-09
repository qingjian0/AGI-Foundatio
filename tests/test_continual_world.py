from agi_ai.continual_world import (
    BooleanDynamicsEnv,
    OnlineBooleanWorldModel,
)


def test_hidden_rule_is_identified_from_partial_transitions() -> None:
    env = BooleanDynamicsEnv("XOR")
    model = OnlineBooleanWorldModel()
    for state, action in ((0, 0), (0, 1), (1, 1)):
        transition = env.step(state, action)
        model.observe(env.family_id, transition.state, transition.action, transition.next_state)

    assert model.candidate_rules(env.family_id) == ("XOR",)
    assert model.predict(env.family_id, 1, 0) == 1


def test_active_probe_selects_an_unseen_discriminative_input() -> None:
    model = OnlineBooleanWorldModel()
    probe = model.select_probe("family")
    assert probe in {(0, 0), (0, 1), (1, 0), (1, 1)}
    model.observe("family", *probe, 0)
    assert model.select_probe("family") != probe


def test_rule_drift_is_detected_and_hypotheses_reopened() -> None:
    model = OnlineBooleanWorldModel()
    env = BooleanDynamicsEnv("XOR")
    for state, action in ((0, 0), (0, 1), (1, 0), (1, 1)):
        transition = env.step(state, action)
        model.observe(env.family_id, transition.state, transition.action, transition.next_state)

    drifted = model.observe("binary-dynamics", 1, 1, 1)
    assert drifted is True
    assert model.drift_count("binary-dynamics") == 1
    assert set(model.candidate_rules("binary-dynamics")) == {"AND", "OR"}


def test_environment_does_not_expose_rule_attribute() -> None:
    env = BooleanDynamicsEnv("AND")
    assert not hasattr(env, "rule")
