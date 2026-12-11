from __future__ import annotations

import json
import re

import torch

from agi_ai.explicit_kv_memory_overwrite import ExplicitKVOverwriteMemoryModel
from agi_ai.explicit_kv_overwrite_v5_1_retrieval import (
    build_explicit_kv_overwrite_v5_1_splits,
    solve_explicit_kv_overwrite_v5_1,
)
from scripts.run_explicit_kv_overwrite_v5_1 import _value_permutation

WRITE_RE = re.compile(r"<WRITE><KEY>(.)<VALUE>(.)</WRITE>")
QUERY_RE = re.compile(r"<QUERY>(.)<ANSWER>$")


def _map_rows(examples):
    grouped = {}
    for row in examples:
        grouped.setdefault(row.metadata["map_id"], row)
    return grouped


def test_v5_1_oracle_hashes_and_schedule_signatures_are_disjoint():
    train, ood = build_explicit_kv_overwrite_v5_1_splits(
        17,
        train_fact_counts=(2, 4),
        ood_fact_counts=(2, 4, 8),
        train_maps_per_cell=8,
        ood_maps_per_cell=8,
        schedule_pool_size=4,
    )
    assert train and ood
    assert all(solve_explicit_kv_overwrite_v5_1(row) == row.target for row in train + ood)

    train_maps = _map_rows(train)
    ood_maps = _map_rows(ood)
    train_hashes = {row.metadata["map_hash"] for row in train_maps.values()}
    ood_hashes = {row.metadata["map_hash"] for row in ood_maps.values()}
    train_histories = {row.metadata["history_hash"] for row in train_maps.values()}
    ood_histories = {row.metadata["history_hash"] for row in ood_maps.values()}
    train_signatures = {row.metadata["schedule_signature"] for row in train_maps.values()}
    ood_signatures = {row.metadata["schedule_signature"] for row in ood_maps.values()}

    assert train_hashes.isdisjoint(ood_hashes)
    assert train_histories.isdisjoint(ood_histories)
    assert train_signatures.isdisjoint(ood_signatures)


def test_v5_1_ood_schedules_are_interleaved_and_update_targets_vary():
    _, ood = build_explicit_kv_overwrite_v5_1_splits(
        29,
        train_fact_counts=(4,),
        ood_fact_counts=(4, 8),
        train_maps_per_cell=8,
        ood_maps_per_cell=8,
        schedule_pool_size=4,
    )
    maps = _map_rows(ood)
    signatures_by_profile = {}
    target_positions_by_profile = {}

    for row in maps.values():
        signature = row.metadata["schedule_signature"]
        events = signature.split("|")
        append_positions = [i for i, event in enumerate(events) if event.startswith("A")]
        update_positions = [i for i, event in enumerate(events) if event.startswith("U")]
        assert update_positions
        assert min(update_positions) < max(append_positions)

        profile = row.metadata["update_profile"]
        signatures_by_profile.setdefault(profile, set()).add(signature)
        positions = json.loads(row.metadata["updated_key_positions"])
        target_positions_by_profile.setdefault(profile, set()).update(positions)

    assert all(len(signatures) >= 2 for signatures in signatures_by_profile.values())
    assert len(target_positions_by_profile["interleaved_two_keys"]) >= 2
    assert len(target_positions_by_profile["interleaved_four_keys"]) >= 2


def test_v5_1_query_position_metadata_matches_prompt():
    train, ood = build_explicit_kv_overwrite_v5_1_splits(
        43,
        train_fact_counts=(4,),
        ood_fact_counts=(4,),
        train_maps_per_cell=4,
        ood_maps_per_cell=4,
        schedule_pool_size=2,
    )
    for row in train + ood:
        writes = WRITE_RE.findall(row.prompt)
        first_seen_event = {}
        for event_position, (key, _value) in enumerate(writes):
            first_seen_event.setdefault(key, event_position)
        query = QUERY_RE.search(row.prompt)
        assert query is not None
        assert int(row.metadata["query_key_position"]) == first_seen_event[query.group(1)]


def test_writer_overwrite_preserves_occupancy_and_untouched_slots():
    model = ExplicitKVOverwriteMemoryModel()
    device = torch.device("cpu")
    memory = model.empty_memory(1, device)
    key_a = torch.tensor([[ord("A")]], dtype=torch.long)
    key_b = torch.tensor([[ord("B")]], dtype=torch.long)
    value_1 = torch.tensor([[ord("1")]], dtype=torch.long)
    value_2 = torch.tensor([[ord("2")]], dtype=torch.long)
    value_3 = torch.tensor([[ord("3")]], dtype=torch.long)
    value_4 = torch.tensor([[ord("4")]], dtype=torch.long)

    memory = model.write(memory, key_a, value_1)
    original = memory.clone()
    overwritten = model.write(memory, key_a, value_2)
    assert overwritten.shape[1] == original.shape[1] == 1
    assert torch.equal(overwritten[:, :, 0, :], original[:, :, 0, :])
    assert not torch.equal(overwritten[:, :, 1, :], original[:, :, 1, :])

    appended = model.write(overwritten, key_b, value_3)
    assert appended.shape[1] == 2
    assert torch.equal(appended[:, :1], overwritten)

    updated_again = model.write(appended, key_a, value_4)
    assert updated_again.shape[1] == 2
    assert torch.equal(updated_again[:, 0, 0, :], appended[:, 0, 0, :])
    assert not torch.equal(updated_again[:, 0, 1, :], appended[:, 0, 1, :])
    assert torch.equal(updated_again[:, 1, :, :], appended[:, 1, :, :])


def test_latest_and_first_slot_controls_are_explicit():
    model = ExplicitKVOverwriteMemoryModel()
    device = torch.device("cpu")
    memory = model.empty_memory(1, device)
    memory = model.write(
        memory,
        torch.tensor([[ord("A")]], dtype=torch.long),
        torch.tensor([[ord("1")]], dtype=torch.long),
    )
    memory = model.write(
        memory,
        torch.tensor([[ord("B")]], dtype=torch.long),
        torch.tensor([[ord("2")]], dtype=torch.long),
    )
    query = torch.tensor([[ord("A")]], dtype=torch.long)

    _, latest_weights = model.read(memory, query, read_mode="latest_slot")
    _, first_weights = model.read(memory, query, read_mode="first_slot")
    assert latest_weights.tolist() == [[0.0, 1.0]]
    assert first_weights.tolist() == [[1.0, 0.0]]


def test_value_permutation_is_deterministic_bijective_and_non_identity():
    for map_id, slots in (("map-a", 2), ("map-b", 4), ("map-c", 8)):
        first = _value_permutation(map_id, slots)
        second = _value_permutation(map_id, slots)
        assert first == second
        assert sorted(first) == list(range(slots))
        assert first != list(range(slots))
