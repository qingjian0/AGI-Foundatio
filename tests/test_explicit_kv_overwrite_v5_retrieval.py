from __future__ import annotations

import json
import re
from collections import defaultdict

from agi_ai.explicit_kv_overwrite_v5_retrieval import (
    build_explicit_kv_overwrite_v5_splits,
    solve_explicit_kv_overwrite_v5,
)


WRITE_RE = re.compile(r"<WRITE><KEY>(.)<VALUE>(.)</WRITE>")


def test_v5_oracle_and_hashes_are_valid_and_disjoint() -> None:
    train, ood = build_explicit_kv_overwrite_v5_splits(
        20261214, train_maps_per_cell=2, ood_maps_per_cell=2
    )
    assert train and ood
    assert all(solve_explicit_kv_overwrite_v5(x) == x.target for x in train + ood)
    train_maps = {x.metadata["map_hash"] for x in train}
    ood_maps = {x.metadata["map_hash"] for x in ood}
    train_histories = {x.metadata["history_hash"] for x in train}
    ood_histories = {x.metadata["history_hash"] for x in ood}
    assert train_maps.isdisjoint(ood_maps)
    assert train_histories.isdisjoint(ood_histories)


def test_v5_includes_interleaved_updates_and_heldout_patterns() -> None:
    _, ood = build_explicit_kv_overwrite_v5_splits(
        31, train_maps_per_cell=1, ood_maps_per_cell=1,
        ood_fact_counts=(4, 8),
    )
    profiles = {x.metadata["update_profile"] for x in ood}
    assert profiles == {"interleaved_double_same", "interleaved_two_keys", "interleaved_four_keys"}
    for item in ood:
        pattern = item.metadata["write_pattern"]
        assert "U" in pattern
        assert pattern != "A" * int(item.metadata["unique_fact_count"]) + "UU"


def test_v5_updated_and_untouched_queries_are_separately_labeled() -> None:
    train, ood = build_explicit_kv_overwrite_v5_splits(
        41, train_maps_per_cell=2, ood_maps_per_cell=2,
        ood_fact_counts=(4,),
    )
    grouped = defaultdict(list)
    for item in train + ood:
        grouped[item.metadata["map_id"]].append(item)
    for examples in grouped.values():
        updated = set(json.loads(examples[0].metadata["updated_keys"]))
        query_keys = {x.metadata["query_key"] for x in examples}
        assert updated <= query_keys
        for item in examples:
            expected = "updated_key" if item.metadata["query_key"] in updated else "untouched_key"
            assert item.metadata["query_type"] == expected
            assert solve_explicit_kv_overwrite_v5(item) == item.target


def test_v5_multiple_keys_and_multiple_updates_match_oracle() -> None:
    _, ood = build_explicit_kv_overwrite_v5_splits(
        53, train_maps_per_cell=1, ood_maps_per_cell=2,
        ood_fact_counts=(4,),
    )
    two_key = [x for x in ood if x.metadata["update_profile"] == "interleaved_two_keys"]
    four_key = [x for x in ood if x.metadata["update_profile"] == "interleaved_four_keys"]
    assert two_key and four_key
    for item in two_key + four_key:
        writes = WRITE_RE.findall(item.prompt)
        latest = {}
        for key, value in writes:
            latest[key] = value
        query = item.metadata["query_key"]
        assert latest[query] == item.target
