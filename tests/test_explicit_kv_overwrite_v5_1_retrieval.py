from __future__ import annotations

import re

from agi_ai.explicit_kv_overwrite_v5_1_retrieval import (
    build_explicit_kv_overwrite_v5_1_splits,
)

WRITE_RE = re.compile(r"<WRITE><KEY>(.)<VALUE>(.)</WRITE>")
QUERY_RE = re.compile(r"<QUERY>(.)<ANSWER>$")


def _oracle(example):
    mapping = {}
    for key, value in WRITE_RE.findall(example.prompt):
        mapping[key] = value
    query = QUERY_RE.search(example.prompt)
    assert query is not None
    return mapping[query.group(1)]


def test_v5_1_oracle_and_canonical_signatures_are_disjoint():
    train, ood = build_explicit_kv_overwrite_v5_1_splits(
        20261214, fact_counts=(4, 8), signatures_per_cell=8,
        replicas_per_signature=1,
    )
    assert train and ood
    assert all(_oracle(row) == row.target for row in train + ood)
    train_sigs = {row.metadata["schedule_signature"] for row in train}
    ood_sigs = {row.metadata["schedule_signature"] for row in ood}
    assert train_sigs.isdisjoint(ood_sigs)
    assert {row.metadata["schedule_hash"] for row in train}.isdisjoint(
        {row.metadata["schedule_hash"] for row in ood}
    )
    assert {row.metadata["map_hash"] for row in train}.isdisjoint(
        {row.metadata["map_hash"] for row in ood}
    )
    assert {row.metadata["history_hash"] for row in train}.isdisjoint(
        {row.metadata["history_hash"] for row in ood}
    )


def test_v5_1_every_update_follows_its_key_append_and_interleaves():
    _, ood = build_explicit_kv_overwrite_v5_1_splits(
        91, fact_counts=(4,), signatures_per_cell=8,
        replicas_per_signature=1,
    )
    seen = set()
    for row in ood:
        signature = row.metadata["schedule_signature"]
        if signature in seen:
            continue
        seen.add(signature)
        events = signature.split("|")
        appended = set()
        last_append_position = max(
            i for i, event in enumerate(events) if event.startswith("A")
        )
        assert any(
            event.startswith("U") and i < last_append_position
            for i, event in enumerate(events)
        )
        for event in events:
            if event.startswith("A"):
                appended.add(int(event[1:]))
            else:
                target = int(event.split("->K")[1])
                assert target in appended


def test_v5_1_update_targets_are_not_fixed_to_early_slots():
    _, ood = build_explicit_kv_overwrite_v5_1_splits(
        712, fact_counts=(8, 16), signatures_per_cell=24,
        replicas_per_signature=1,
    )
    targets = []
    for row in ood:
        if row.metadata["query_type"] == "updated_key":
            targets.append(int(row.metadata["query_insertion_index"]))
    assert targets
    assert max(targets) >= 4
    assert len(set(targets)) >= 4


def test_v5_1_has_multiple_random_schedules_per_fact_count():
    train, ood = build_explicit_kv_overwrite_v5_1_splits(
        1001, fact_counts=(4, 8), signatures_per_cell=12,
        replicas_per_signature=1,
    )
    for rows in (train, ood):
        by_count = {}
        for row in rows:
            by_count.setdefault(row.metadata["fact_count"], set()).add(
                row.metadata["schedule_signature"]
            )
        assert all(len(signatures) > 1 for signatures in by_count.values())


def test_v5_1_records_updated_key_and_update_event_positions():
    import json

    train, ood = build_explicit_kv_overwrite_v5_1_splits(
        20261215, fact_counts=(8,), signatures_per_cell=8,
        replicas_per_signature=1,
    )
    for row in train + ood:
        updated_positions = set(json.loads(row.metadata["updated_key_positions"]))
        update_event_positions = json.loads(row.metadata["update_event_positions"])
        assert updated_positions
        assert update_event_positions
        query_position = int(row.metadata["query_insertion_index"])
        assert (row.metadata["query_type"] == "updated_key") == (
            query_position in updated_positions
        )
        assert all(0 <= position < 8 + len(update_event_positions)
                   for position in update_event_positions)
