from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace

import pytest

from agi_ai.explicit_kv_retrieval import build_explicit_kv_splits, shuffle_bindings
from agi_ai.symbolic_oracle import solve_example


def test_explicit_kv_oracle_solves_all_train_and_ood_queries() -> None:
    train, ood = build_explicit_kv_splits(17)
    assert train and ood
    assert all(solve_example(item) == item.target for item in train + ood)


def test_explicit_kv_maps_have_complete_query_coverage() -> None:
    train, ood = build_explicit_kv_splits(23, (2, 4), 3, 2)
    for split in (train, ood):
        grouped = defaultdict(list)
        for item in split:
            grouped[item.metadata["map_id"]].append(item)
        for examples in grouped.values():
            count = int(examples[0].metadata["fact_count"])
            assert len(examples) == count
            assert len({item.metadata["query_key"] for item in examples}) == count
            assert len({item.target for item in examples}) == count


def test_explicit_kv_train_and_ood_map_hashes_are_disjoint() -> None:
    train, ood = build_explicit_kv_splits(29)
    assert {x.metadata["map_hash"] for x in train}.isdisjoint(
        {x.metadata["map_hash"] for x in ood}
    )


def test_explicit_kv_extrapolates_fact_count_without_training_on_larger_maps() -> None:
    train, ood = build_explicit_kv_splits(
        30, (2, 4, 8), 2, 2, ood_fact_counts=(2, 4, 8, 16)
    )
    assert {int(x.metadata["fact_count"]) for x in train} == {2, 4, 8}
    assert {int(x.metadata["fact_count"]) for x in ood} == {2, 4, 8, 16}
    assert all(solve_example(item) == item.target for item in train + ood)


def test_explicit_kv_oracle_uses_prompt_not_target_or_metadata() -> None:
    train, _ = build_explicit_kv_splits(31, (2,), 1, 1)
    poisoned = replace(train[0], target="!", metadata={"query_key": "?"})
    assert solve_example(poisoned) != poisoned.target


def test_explicit_kv_shuffled_binding_changes_oracle_target() -> None:
    train, _ = build_explicit_kv_splits(37, (4,), 1, 1)
    original = train[0]
    shuffled = shuffle_bindings(original, 41)
    assert shuffled.prompt != original.prompt
    assert shuffled.target == solve_example(shuffled)
    assert shuffled.target != original.target
    for seed in range(20):
        corrupted = shuffle_bindings(original, seed)
        assert corrupted.target != original.target
        assert corrupted.target == solve_example(corrupted)


def test_explicit_kv_rejects_missing_query_key() -> None:
    train, _ = build_explicit_kv_splits(43, (2,), 1, 1)
    item = train[0]
    malformed = replace(
        item,
        prompt=item.prompt.rsplit("<QUERY>", 1)[0] + "<QUERY>?<ANSWER>",
    )
    with pytest.raises(ValueError, match="absent"):
        solve_example(malformed)


def test_explicit_kv_rejects_duplicate_keys() -> None:
    train, _ = build_explicit_kv_splits(47, (2,), 1, 1)
    item = train[0]
    keys = re.findall(r"<KEY>(.)<VALUE>", item.prompt)
    malformed_prompt = item.prompt.replace(
        f"<KEY>{keys[1]}<VALUE>", f"<KEY>{keys[0]}<VALUE>", 1
    )
    with pytest.raises(ValueError, match="duplicate"):
        solve_example(replace(item, prompt=malformed_prompt))


def test_explicit_kv_supports_32_fact_ood_maps():
    train, ood = build_explicit_kv_splits(
        20261212, (2, 4, 8), 2, 2, ood_fact_counts=(2, 4, 8, 16, 32)
    )
    assert {int(x.metadata["fact_count"]) for x in train} == {2, 4, 8}
    assert {int(x.metadata["fact_count"]) for x in ood} == {2, 4, 8, 16, 32}
    grouped = defaultdict(list)
    for item in ood:
        grouped[item.metadata["map_id"]].append(item)
    assert max(len(items) for items in grouped.values()) == 32
    assert all(solve_example(item) == item.target for item in ood)


def test_explicit_kv_supports_32_and_64_distinct_single_byte_symbols() -> None:
    from agi_ai.explicit_kv_retrieval import KEYS, VALUES

    assert len(KEYS) >= 64
    assert len(VALUES) >= 64
    assert not ({"<", ">"} & set(KEYS))
    assert not ({"<", ">"} & set(VALUES))
    train, ood = build_explicit_kv_splits(
        20261212,
        fact_counts=(2, 4, 8),
        train_maps_per_length=1,
        ood_maps_per_length=1,
        ood_fact_counts=(2, 4, 8, 16, 32, 64),
    )
    assert {int(x.metadata["fact_count"]) for x in train} == {2, 4, 8}
    assert {int(x.metadata["fact_count"]) for x in ood} == {2, 4, 8, 16, 32, 64}
    assert all(solve_example(item) == item.target for item in train + ood)
    assert {x.metadata["map_hash"] for x in train}.isdisjoint(
        {x.metadata["map_hash"] for x in ood}
    )
