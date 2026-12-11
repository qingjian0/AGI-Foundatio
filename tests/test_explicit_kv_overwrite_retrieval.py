from __future__ import annotations

from collections import defaultdict

from agi_ai.explicit_kv_overwrite_retrieval import (
    build_explicit_kv_overwrite_splits,
    solve_overwrite_example,
)


def test_overwrite_splits_are_oracle_correct_and_hash_disjoint() -> None:
    train, ood = build_explicit_kv_overwrite_splits(20261213)
    assert train and ood
    assert all(solve_overwrite_example(item) == item.target for item in train + ood)
    train_hashes = {item.metadata["map_hash"] for item in train}
    ood_hashes = {item.metadata["map_hash"] for item in ood}
    assert train_hashes.isdisjoint(ood_hashes)


def test_each_map_contains_two_updates_and_queries_latest_value() -> None:
    train, _ = build_explicit_kv_overwrite_splits(
        29, train_fact_counts=(4,), train_maps_per_length=2, ood_maps_per_length=1,
        ood_fact_counts=(4,),
    )
    grouped = defaultdict(list)
    for item in train:
        grouped[item.metadata["map_id"]].append(item)
    for examples in grouped.values():
        count = int(examples[0].metadata["unique_fact_count"])
        assert len(examples) == count
        assert int(examples[0].metadata["write_event_count"]) == count + 2
        overwritten_key = examples[0].metadata["overwritten_key"]
        overwritten = next(x for x in examples if x.metadata["query_key"] == overwritten_key)
        assert solve_overwrite_example(overwritten) == overwritten.target
        writes = [
            part.split("</WRITE>", 1)[0]
            for part in overwritten.prompt.split("<WRITE>")[1:]
        ]
        overwritten_values = [
            part.split("<VALUE>", 1)[1].replace("</WRITE>", "")
            for part in writes
            if part.split("<KEY>", 1)[1][0] == overwritten_key
        ]
        assert len(overwritten_values) == 3
        assert overwritten_values[-1] == overwritten.target
        assert overwritten_values[0] != overwritten.target


def test_overwrite_protocol_generates_32_fact_ood_maps() -> None:
    train, ood = build_explicit_kv_overwrite_splits(
        31,
        train_fact_counts=(2, 4, 8),
        train_maps_per_length=1,
        ood_maps_per_length=1,
        ood_fact_counts=(32,),
    )
    assert {int(x.metadata["unique_fact_count"]) for x in train} == {2, 4, 8}
    assert {int(x.metadata["unique_fact_count"]) for x in ood} == {32}
    assert all(solve_overwrite_example(item) == item.target for item in train + ood)
