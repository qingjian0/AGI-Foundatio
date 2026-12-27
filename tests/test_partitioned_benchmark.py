from __future__ import annotations

import pytest

from agi_ai.benchmark import TaskExample, serialize_example, validate_suite
from agi_ai.partitioned_benchmark import (
    build_partitioned_suite,
    build_suite,
    grid_planning,
    sequential_transition,
)


def test_suite_is_deterministic_and_balanced() -> None:
    a = build_partitioned_suite(seed=17, examples_per_task=12)
    b = build_partitioned_suite(seed=17, examples_per_task=12)
    assert a == b
    assert set(a) == {"train", "dev", "test", "ood"}
    assert all(len(items) == 72 for items in a.values())
    for split, items in a.items():
        assert {item.split for item in items} == {split}


def test_splits_have_disjoint_prompts_and_example_ids() -> None:
    partitions = build_partitioned_suite(seed=31, examples_per_task=20)
    prompt_sets = {
        split: {(item.task, item.prompt) for item in items}
        for split, items in partitions.items()
    }
    for left, left_items in prompt_sets.items():
        for right, right_items in prompt_sets.items():
            if left < right:
                assert left_items.isdisjoint(right_items)


def test_all_task_families_are_present_in_every_split() -> None:
    partitions = build_partitioned_suite(examples_per_task=2)
    expected = {
        "delayed_retrieval",
        "compositional_rules",
        "causal_intervention",
        "grid_planning",
        "selective_unknown",
        "sequential_transition",
    }
    for items in partitions.values():
        assert {item.task for item in items} == expected


def test_causal_targets_follow_split_specific_equations() -> None:
    partitions = build_partitioned_suite(seed=4, examples_per_task=20)
    for split, examples in partitions.items():
        causal = [item for item in examples if item.task == "causal_intervention"]
        for item in causal:
            u = int(item.metadata["exogenous_u"])
            x = int(item.metadata["observed_x"])
            if split == "ood":
                assert item.target == str((1 - x) ^ u)
            elif item.metadata["equation"].startswith("AND"):
                assert item.target == str(1 & u)
            else:
                assert item.target == str(1 | u)


def test_ood_composition_uses_held_out_four_variable_rule() -> None:
    partitions = build_partitioned_suite(seed=9, examples_per_task=8)
    train = [item.prompt for item in partitions["train"] if item.task == "compositional_rules"]
    ood = [item.prompt for item in partitions["ood"] if item.task == "compositional_rules"]
    assert all("AND(OR(" in prompt and "XOR(" in prompt for prompt in train)
    assert all("XOR(AND(" in prompt and "OR(" in prompt for prompt in ood)


def test_ood_grid_uses_larger_size_range() -> None:
    partitions = build_partitioned_suite(seed=7, examples_per_task=8)
    train = [item.prompt for item in partitions["train"] if item.task == "grid_planning"]
    ood = [item.prompt for item in partitions["ood"] if item.task == "grid_planning"]
    assert all(int(prompt.split("width=")[1].split(";")[0]) < 11 for prompt in train)
    assert all(int(prompt.split("width=")[1].split(";")[0]) >= 8 for prompt in ood)


def test_backward_compatible_train_ood_suite() -> None:
    train, ood = build_suite(seed=5, examples_per_task=3)
    assert len(train) == len(ood) == 18
    assert {item.split for item in train} == {"train"}
    assert {item.split for item in ood} == {"ood"}


def test_serialization_is_stable_jsonl() -> None:
    partitions = build_partitioned_suite(seed=1, examples_per_task=1)
    record = serialize_example(partitions["train"][0])
    assert '"task"' in record
    assert '"prompt"' in record


def test_invalid_suite_size_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_partitioned_suite(examples_per_task=0)


def test_validation_rejects_malformed_answer_marker() -> None:
    with pytest.raises(ValueError):
        validate_suite([TaskExample("x", "train", "no marker", "yes", {})])



def test_grid_tasks_include_obstacles_and_nontrivial_detours() -> None:
    examples = grid_planning(seed=29, count=40, split="ood")
    detours = 0
    for example in examples:
        prompt = example.prompt
        assert "obstacles=" in prompt
        obstacle_field = prompt.split("obstacles=", 1)[1].split(";", 1)[0]
        assert obstacle_field != "none"
        start_field = prompt.split("start=", 1)[1].split(";", 1)[0]
        goal_field = prompt.split("goal=", 1)[1].split(" ", 1)[0]
        start = tuple(map(int, start_field.split(",")))
        goal = tuple(map(int, goal_field.split(",")))
        manhattan = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
        detours += int(len(example.target) > manhattan)
    assert detours > 0



def test_sequential_ood_holds_out_longer_action_sequences() -> None:
    train = sequential_transition(seed=41, count=24, split="train")
    ood = sequential_transition(seed=41, count=24, split="ood")
    assert all(2 <= int(item.metadata["sequence_length"]) <= 4 for item in train)
    assert all(6 <= int(item.metadata["sequence_length"]) <= 8 for item in ood)
    assert all(len(item.prompt.split("<ACTIONS>", 1)[1].split("<QUERY>", 1)[0].split(";")) >= 6 for item in ood)
    assert {(item.prompt, item.target) for item in train}.isdisjoint(
        {(item.prompt, item.target) for item in ood}
    )



def test_medium_suite_generation_passes_cross_split_duplicate_guard() -> None:
    partitions = build_partitioned_suite(seed=101, examples_per_task=32)
    assert sum(len(items) for items in partitions.values()) == 768
    prompt_sets = {
        split: {(item.task, item.prompt) for item in items}
        for split, items in partitions.items()
    }
    for left, left_items in prompt_sets.items():
        for right, right_items in prompt_sets.items():
            if left < right:
                assert left_items.isdisjoint(right_items)
