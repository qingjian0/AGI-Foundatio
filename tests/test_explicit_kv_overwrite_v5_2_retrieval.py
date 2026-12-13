from __future__ import annotations

import json
import re

import pytest

from agi_ai.explicit_kv_overwrite_v5_2_retrieval import (
    KEY_COMPONENTS,
    _coverage_key_pairs,
    _key_pair_partition,
    build_explicit_kv_overwrite_v5_2_splits,
    decode_key_hex,
    encode_key_hex,
    parse_v5_2_prompt,
)

WRITE_RE = re.compile(
    r"<WRITE><KEY>([0-9a-f]{4})<VALUE>([0-9a-f]{2})</WRITE>"
)
QUERY_RE = re.compile(r"<QUERY>([0-9a-f]{4})<ANSWER>$")


def _oracle(example):
    writes, query = parse_v5_2_prompt(example.prompt)
    memory = {}
    for key, value in writes:
        memory[key] = value
    return chr(memory[query])


def test_v5_2_key_hex_round_trip_and_component_bounds():
    values = (KEY_COMPONENTS[0], KEY_COMPONENTS[-1])
    for first in values:
        for second in values:
            key = (first, second)
            assert decode_key_hex(encode_key_hex(key)) == key
    with pytest.raises(ValueError):
        decode_key_hex("2000")
    with pytest.raises(ValueError):
        decode_key_hex("200")
    with pytest.raises(ValueError):
        encode_key_hex((0x20, 0x7F))


def test_v5_2_parser_round_trips_multiple_writes_and_queries():
    prompt = (
        "<WRITE><KEY>2021<VALUE>41</WRITE>"
        "<WRITE><KEY>5f5e<VALUE>7e</WRITE>"
        "<QUERY>2021<ANSWER>"
    )
    writes, query = parse_v5_2_prompt(prompt)
    assert writes == [((0x20, 0x21), 0x41), ((0x5F, 0x5E), 0x7E)]
    assert query == (0x20, 0x21)
    with pytest.raises(ValueError):
        parse_v5_2_prompt("<WRITE><KEY>zzzz<VALUE>41</WRITE><QUERY>2021<ANSWER>")


def test_v5_2_full_pair_partition_is_seeded_random_and_marginally_complete():
    train_pairs, ood_pairs = _key_pair_partition(20261221)
    train_pairs_again, ood_pairs_again = _key_pair_partition(20261221)
    assert len(train_pairs) == 3072
    assert len(ood_pairs) == 1024
    assert set(train_pairs).isdisjoint(ood_pairs)
    assert train_pairs == train_pairs_again
    assert ood_pairs == ood_pairs_again
    for pairs in (train_pairs, ood_pairs):
        for position in (0, 1):
            assert {pair[position] for pair in pairs} == set(KEY_COMPONENTS)


def test_v5_2_coverage_map_uses_only_its_partition_pairs():
    train_pool, ood_pool = _key_pair_partition(20261221)
    train_coverage = _coverage_key_pairs(train_pool, 20261222)
    ood_coverage = _coverage_key_pairs(ood_pool, 20261223)
    assert len(train_coverage) == len(KEY_COMPONENTS)
    assert len(ood_coverage) == len(KEY_COMPONENTS)
    assert set(train_coverage).issubset(set(train_pool))
    assert set(ood_coverage).issubset(set(ood_pool))
    assert set(train_coverage).isdisjoint(set(ood_pool))
    assert set(ood_coverage).isdisjoint(set(train_pool))
    for pairs in (train_coverage, ood_coverage):
        for position in (0, 1):
            assert {pair[position] for pair in pairs} == set(KEY_COMPONENTS)


def test_v5_2_pair_split_has_seen_components_but_zero_pair_overlap():
    train, ood = build_explicit_kv_overwrite_v5_2_splits(
        20261221,
        fact_counts=(4, 8, 16),
        signatures_per_cell=4,
        replicas_per_signature=1,
    )
    train_pairs = set()
    ood_pairs = set()
    for row in train:
        pairs = json.loads(row.metadata["map_key_pairs"])
        train_pairs.update(decode_key_hex(pair) for pair in pairs)
    for row in ood:
        pairs = json.loads(row.metadata["map_key_pairs"])
        ood_pairs.update(decode_key_hex(pair) for pair in pairs)
    assert train_pairs.isdisjoint(ood_pairs)
    for position in (0, 1):
        assert {pair[position] for pair in train_pairs} == set(KEY_COMPONENTS)
        assert {pair[position] for pair in ood_pairs} == set(KEY_COMPONENTS)


def test_v5_2_symbolic_oracle_and_all_structural_hashes_are_disjoint():
    train, ood = build_explicit_kv_overwrite_v5_2_splits(
        91,
        fact_counts=(4, 8, 16, 32),
        signatures_per_cell=4,
        replicas_per_signature=1,
    )
    assert train and ood
    assert all(_oracle(row) == row.target for row in train + ood)
    for field in ("schedule_hash", "map_hash", "history_hash"):
        assert {row.metadata[field] for row in train}.isdisjoint(
            {row.metadata[field] for row in ood}
        )


def test_v5_2_supports_64_fact_maps_and_last_write_wins():
    train, ood = build_explicit_kv_overwrite_v5_2_splits(
        712,
        fact_counts=(64,),
        signatures_per_cell=4,
        replicas_per_signature=1,
    )
    assert train and ood
    for row in train + ood:
        assert _oracle(row) == row.target
        writes, query = parse_v5_2_prompt(row.prompt)
        assert len(writes) in (64, 65, 66, 68)
        assert query in {key for key, _ in writes}


def test_v5_2_generation_is_deterministic():
    left = build_explicit_kv_overwrite_v5_2_splits(
        1001, fact_counts=(4, 8), signatures_per_cell=4
    )
    right = build_explicit_kv_overwrite_v5_2_splits(
        1001, fact_counts=(4, 8), signatures_per_cell=4
    )
    assert [(x.prompt, x.target, x.metadata) for x in left[0]] == [
        (x.prompt, x.target, x.metadata) for x in right[0]
    ]
    assert [(x.prompt, x.target, x.metadata) for x in left[1]] == [
        (x.prompt, x.target, x.metadata) for x in right[1]
    ]
