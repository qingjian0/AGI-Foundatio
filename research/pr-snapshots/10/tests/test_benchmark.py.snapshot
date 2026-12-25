from __future__ import annotations

import pytest

from agi_ai.benchmark import build_suite, serialize_example, validate_suite


def test_suite_is_deterministic_and_balanced() -> None:
    train_a, ood_a = build_suite(seed=17, examples_per_task=12)
    train_b, ood_b = build_suite(seed=17, examples_per_task=12)
    assert train_a == train_b
    assert ood_a == ood_b
    assert len(train_a) == len(ood_a) == 72
    assert {item.split for item in train_a} == {"train"}
    assert {item.split for item in ood_a} == {"ood"}


def test_all_task_families_are_present() -> None:
    train, ood = build_suite(examples_per_task=2)
    expected = {
        "delayed_retrieval",
        "compositional_rules",
        "causal_intervention",
        "grid_planning",
        "selective_unknown",
        "causal_identifiability",
    }
    assert {item.task for item in train} == expected
    assert {item.task for item in ood} == expected


def test_causal_targets_follow_intervention_not_observation() -> None:
    _, ood = build_suite(seed=4, examples_per_task=20)
    causal = [item for item in ood if item.task == "causal_intervention"]
    for item in causal:
        u = int(item.metadata["exogenous_u"])
        intervention = 1 - int(item.metadata["observed_x"])
        assert item.target == str(intervention & u)


def test_ood_composition_is_a_held_out_rule_family() -> None:
    train, ood = build_suite(seed=9, examples_per_task=8)
    train_prompts = [item.prompt for item in train if item.task == "compositional_rules"]
    ood_prompts = [item.prompt for item in ood if item.task == "compositional_rules"]
    assert all("AND(OR(A,B),C)" in prompt for prompt in train_prompts)
    assert all("XOR(AND(A,B),C)" in prompt for prompt in ood_prompts)


def test_serialization_is_stable_jsonl() -> None:
    train, _ = build_suite(seed=1, examples_per_task=1)
    record = serialize_example(train[0])
    assert '"task"' in record
    assert '"prompt"' in record


def test_invalid_suite_size_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_suite(examples_per_task=0)


def test_validation_rejects_malformed_answer_marker() -> None:
    from agi_ai.benchmark import TaskExample

    with pytest.raises(ValueError):
        validate_suite([TaskExample("x", "train", "no marker", "yes", {})])



def test_causal_identifiability_covers_abstention_intervention_and_evidence() -> None:
    from agi_ai.benchmark import causal_identifiability

    examples = causal_identifiability(seed=17, count=9, split="train")
    assert len(examples) == 9
    by_scenario = {item.metadata["scenario"]: item for item in examples}
    assert by_scenario["observational_equivalence"].target == "ABSTAIN"
    assert by_scenario["discriminating_intervention"].target == "RANDOMIZE"
    assert by_scenario["randomized_effect"].target == "EFFECT"
    assert by_scenario["no_detectable_effect"].target == "NO_EFFECT"
    assert by_scenario["uncertain_effect"].target == "ABSTAIN"


def test_causal_identifiability_ood_changes_variable_names_and_threshold() -> None:
    from agi_ai.benchmark import causal_identifiability

    examples = causal_identifiability(seed=29, count=9, split="ood")
    observational = next(
        item for item in examples
        if item.metadata["scenario"] == "observational_equivalence"
    )
    effect = next(
        item for item in examples
        if item.metadata["scenario"] == "randomized_effect"
    )
    assert "Q=" in observational.prompt
    assert "R=" in observational.prompt
    assert observational.target == "ABSTAIN"
    assert effect.metadata["threshold"] == "0.65"
    assert effect.target == "EFFECT"
