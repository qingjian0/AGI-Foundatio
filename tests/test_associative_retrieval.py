from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import pytest

from agi_ai.associative_retrieval import (
    build_associative_retrieval_examples,
    build_associative_retrieval_splits,
)
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel
from agi_ai.symbolic_oracle import solve_example


def test_associative_retrieval_oracle_solves_prompt_only() -> None:
    train, evaluations = build_associative_retrieval_splits(17, 24, 8)
    assert len(train) == 72
    assert {len(items) for items in evaluations.values()} == {16, 24}
    for example in train + [item for items in evaluations.values() for item in items]:
        assert solve_example(example) == example.target


def test_training_maps_are_shared_across_all_key_queries() -> None:
    train, _ = build_associative_retrieval_splits(23, 24, 8)
    grouped = defaultdict(list)
    for item in train:
        grouped[item.metadata["map_id"]].append(item)
    assert sorted(len(group) for group in grouped.values()) == [2] * 12 + [4] * 6 + [8] * 3
    for group in grouped.values():
        fact_count = int(group[0].metadata["fact_count"])
        query_keys = {item.metadata["query_key"] for item in group}
        assert len(group) == fact_count
        assert query_keys == {
            f"K{index:02d}"
            for index in range(32)
            if any(f"K{index:02d}=" in item.prompt for item in group)
        }
        fact_sets = {
            frozenset(
                item.prompt.split("<FACTS> ", 1)[1].split(" <QUERY>", 1)[0].split(";")
            )
            for item in group
        }
        normalized = fact_sets
        assert len(normalized) == 1


def test_train_and_ood_maps_are_disjoint() -> None:
    train, evaluations = build_associative_retrieval_splits(29, 24, 8)
    train_ids = {item.metadata["map_id"] for item in train}
    eval_ids = {
        item.metadata["map_id"]
        for items in evaluations.values()
        for item in items
    }
    assert train_ids.isdisjoint(eval_ids)


def test_ood_maps_query_every_key_and_cover_full_lengths() -> None:
    _, evaluations = build_associative_retrieval_splits(31, 24, 8)
    for length, items in evaluations.items():
        grouped = defaultdict(list)
        for item in items:
            grouped[item.metadata["map_id"]].append(item)
        assert all(len(group) == length for group in grouped.values())
        assert all(
            len({item.metadata["query_key"] for item in group}) == length
            for group in grouped.values()
        )


def test_associative_retrieval_targets_are_single_byte_symbols() -> None:
    train, evaluations = build_associative_retrieval_splits(37, 24, 8)
    examples = train + [item for items in evaluations.values() for item in items]
    assert {item.target for item in examples} <= set("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")
    assert all(len(item.target.encode("utf-8")) == 1 for item in examples)


def test_query_position_is_recorded_and_covers_three_buckets() -> None:
    examples = build_associative_retrieval_examples(41, 8, (8,), "train")
    assert {item.metadata["query_position_bucket"] for item in examples} == {
        "early", "middle", "late"
    }
    for item in examples:
        index = int(item.metadata["query_index"])
        fact_count = int(item.metadata["fact_count"])
        assert 0 <= index < fact_count
        assert item.metadata["query_position_bucket"] in {"early", "middle", "late"}


def test_associative_retrieval_models_have_matched_parameter_budgets() -> None:
    models = [
        FoundationModel(),
        FoundationMemoryModel(memory_capacity=64),
        FoundationMemoryModel(memory_capacity=256),
        FoundationMemoryModel(memory_read_mode="disabled"),
        FoundationMemoryModel(memory_read_mode="shuffled_values"),
    ]
    assert {
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        for model in models
    } == {129_600}


def test_associative_oracle_ignores_target_and_metadata() -> None:
    examples = build_associative_retrieval_examples(43, 2, (2,), "train")
    poisoned = replace(examples[0], target="!", metadata={"query_key": "K31"})
    assert solve_example(poisoned) != poisoned.target


def test_associative_oracle_rejects_missing_query_key() -> None:
    examples = build_associative_retrieval_examples(47, 2, (2,), "train")
    query_key = examples[0].metadata["query_key"]
    prompt = examples[0].prompt.replace(
        f"<QUERY> {query_key} <ANSWER>", "<QUERY> K99 <ANSWER>"
    )
    malformed = replace(examples[0], prompt=prompt)
    with pytest.raises(ValueError, match="absent"):
        solve_example(malformed)
