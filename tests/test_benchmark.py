from __future__ import annotations

import pytest

from agi_ai.benchmark import (
    build_suite,
    build_suite_with_validation,
    serialize_example,
    validate_suite,
)


def test_suite_is_deterministic_and_balanced() -> None:
    train_a, ood_a = build_suite(seed=17, examples_per_task=12)
    train_b, ood_b = build_suite(seed=17, examples_per_task=12)
    assert train_a == train_b
    assert ood_a == ood_b
    assert len(train_a) == len(ood_a) == 60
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


def test_retrieval_distractor_count_is_configurable() -> None:
    train, ood = build_suite(seed=17, examples_per_task=2, retrieval_distractors=2)
    train_retrieval = [item for item in train if item.task == "delayed_retrieval"]
    ood_retrieval = [item for item in ood if item.task == "delayed_retrieval"]
    assert len(train_retrieval) == len(ood_retrieval) == 2
    assert all(item.prompt.count("noise") == 2 for item in train_retrieval + ood_retrieval)
    assert all(len(item.prompt.encode("utf-8")) < 128 for item in train_retrieval + ood_retrieval)


def test_negative_retrieval_distractor_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="distractors"):
        build_suite(seed=17, examples_per_task=1, retrieval_distractors=-1)



def test_three_way_suite_is_deterministic_balanced_and_disjoint() -> None:
    train_a, validation_a, ood_a = build_suite_with_validation(
        seed=17, examples_per_task=12
    )
    train_b, validation_b, ood_b = build_suite_with_validation(
        seed=17, examples_per_task=12
    )
    assert (train_a, validation_a, ood_a) == (train_b, validation_b, ood_b)
    assert len(train_a) == len(validation_a) == len(ood_a) == 60
    assert {item.split for item in train_a} == {"train"}
    assert {item.split for item in validation_a} == {"validation"}
    assert {item.split for item in ood_a} == {"ood"}
    prompt_sets = [{item.prompt for item in split} for split in (train_a, validation_a, ood_a)]
    assert not (prompt_sets[0] & prompt_sets[1])
    assert not (prompt_sets[0] & prompt_sets[2])
    assert not (prompt_sets[1] & prompt_sets[2])


def test_validation_uses_training_grammar_with_disjoint_entity_namespaces() -> None:
    train, validation, ood = build_suite_with_validation(seed=9, examples_per_task=8)
    train_rules = [item.prompt for item in train if item.task == "compositional_rules"]
    validation_rules = [item.prompt for item in validation if item.task == "compositional_rules"]
    ood_rules = [item.prompt for item in ood if item.task == "compositional_rules"]
    assert all("AND(OR(A,B),C)" in prompt for prompt in train_rules + validation_rules)
    assert all("XOR(AND(A,B),C)" in prompt for prompt in ood_rules)

    train_keys = {item.metadata["key"] for item in train if item.task == "delayed_retrieval"}
    validation_keys = {
        item.metadata["key"] for item in validation if item.task == "delayed_retrieval"
    }
    ood_keys = {item.metadata["key"] for item in ood if item.task == "delayed_retrieval"}
    assert not (train_keys & validation_keys or train_keys & ood_keys or validation_keys & ood_keys)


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


def test_causal_suite_is_opt_in_and_disjoint() -> None:
    splits = build_suite_with_validation(seed=17, examples_per_task=9, include_causal=True)
    assert all(len(split) == 54 for split in splits)
    validate_suite(item for split in splits for item in split)


def test_delayed_retrieval_v2_has_matched_disjoint_random_key_and_value_ids() -> None:
    from agi_ai.benchmark import delayed_retrieval_v2

    train = delayed_retrieval_v2(seed=17, count=128, split="train")
    ood = delayed_retrieval_v2(seed=1017, count=128, split="ood")
    train_keys = {item.metadata["key"] for item in train}
    ood_keys = {item.metadata["key"] for item in ood}
    train_values = {item.target for item in train}
    ood_values = {item.target for item in ood}
    assert train_keys.isdisjoint(ood_keys)
    assert train_values.isdisjoint(ood_values)
    assert all(len(key) == 5 for key in train_keys | ood_keys)
    assert all(len(item.prompt.encode("utf-8")) <= 128 for item in train + ood)
    assert all(item.prompt.endswith("<ANSWER>") for item in train + ood)


def test_build_suite_v2_is_deterministic_balanced_and_context_safe() -> None:
    from agi_ai.benchmark import build_suite_v2

    train_a, ood_a = build_suite_v2(seed=17, examples_per_task=128)
    train_b, ood_b = build_suite_v2(seed=17, examples_per_task=128)
    assert train_a == train_b
    assert ood_a == ood_b
    assert len(train_a) == len(ood_a) == 640
    assert {item.task for item in train_a} == {
        "delayed_retrieval", "compositional_rules", "causal_intervention",
        "grid_planning", "selective_unknown",
    }
    delayed = [item for item in train_a + ood_a if item.task == "delayed_retrieval"]
    assert max(len(item.prompt.encode("utf-8")) for item in delayed) <= 128
