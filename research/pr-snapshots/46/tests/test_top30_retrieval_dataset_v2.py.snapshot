"""Regression tests for factor-isolated Top-30 retrieval benchmark v2."""
from __future__ import annotations

from scripts.top30_retrieval_dataset_v2 import (
    build_suite,
    manifest_sha256,
    parse_prompt,
    symbolic_lookup,
    validate_suite,
)


def test_v2_builds_balanced_mixed_unknown_splits_and_oracle() -> None:
    suite = build_suite(seed=17, examples_per_fact_count=4)
    report = validate_suite(suite)
    assert report["status"] == "PASS"
    for rows in suite.values():
        assert len(rows) == 48
        assert sum(row.metadata["answerable"] == "true" for row in rows) == 24
        assert sum(row.metadata["answerable"] == "false" for row in rows) == 24
        assert all(symbolic_lookup(row) == row.target for row in rows)


def test_assignment_ood_reuses_keys_and_values_but_not_pairs() -> None:
    suite = build_suite(seed=29, examples_per_fact_count=4)
    train = [row for row in suite["train"] if row.metadata["answerable"] == "true"]
    assignment = [
        row for row in suite["assignment_ood"] if row.metadata["answerable"] == "true"
    ]
    train_pairs = {pair for row in train for pair in parse_prompt(row.prompt)[0]}
    test_pairs = {pair for row in assignment for pair in parse_prompt(row.prompt)[0]}
    train_keys = {key for row in train for key, _ in parse_prompt(row.prompt)[0]}
    test_keys = {key for row in assignment for key, _ in parse_prompt(row.prompt)[0]}
    train_values = {value for row in train for _, value in parse_prompt(row.prompt)[0]}
    test_values = {value for row in assignment for _, value in parse_prompt(row.prompt)[0]}
    assert train_pairs.isdisjoint(test_pairs)
    assert train_keys == test_keys
    assert train_values == test_values


def test_key_id_and_prefix_ood_are_isolated() -> None:
    suite = build_suite(seed=43, examples_per_fact_count=4)
    train_keys = {
        key for row in suite["train"] if row.metadata["answerable"] == "true"
        for key, _ in parse_prompt(row.prompt)[0]
    }
    key_id_keys = {
        key for row in suite["key_id_ood"] if row.metadata["answerable"] == "true"
        for key, _ in parse_prompt(row.prompt)[0]
    }
    prefix_keys = {
        key for row in suite["key_prefix_ood"] if row.metadata["answerable"] == "true"
        for key, _ in parse_prompt(row.prompt)[0]
    }
    assert all(key[0] == "K" and int(key[1:]) >= 64 for key in key_id_keys)
    assert train_keys.isdisjoint(key_id_keys)
    assert all(key[0] == "X" for key in prefix_keys)


def test_unseen_values_and_format_generalization_are_separate() -> None:
    suite = build_suite(seed=17, examples_per_fact_count=4)
    train_values = {
        value for row in suite["train"] if row.metadata["answerable"] == "true"
        for _, value in parse_prompt(row.prompt)[0]
    }
    unseen_values = {
        value for row in suite["unseen_value_ood"] if row.metadata["answerable"] == "true"
        for _, value in parse_prompt(row.prompt)[0]
    }
    assert train_values.isdisjoint(unseen_values)
    assert all(row.metadata["format"] == "alternate" for row in suite["format_ood"])
    assert all(row.metadata["format"] == "canonical" for row in suite["assignment_ood"])


def test_unknown_queries_are_in_vocabulary_but_absent_from_current_prompt() -> None:
    suite = build_suite(seed=17, examples_per_fact_count=4)
    for rows in suite.values():
        answerable = [row for row in rows if row.metadata["answerable"] == "true"]
        fact_vocab = {
            key for row in answerable for key, _ in parse_prompt(row.prompt)[0]
        }
        for row in rows:
            if row.metadata["answerable"] == "false":
                facts, query = parse_prompt(row.prompt)
                assert query in fact_vocab
                assert query not in {key for key, _ in facts}
                assert row.target == "UNKNOWN"


def test_manifest_is_deterministic_and_seed_sensitive() -> None:
    first = build_suite(seed=17, examples_per_fact_count=4)
    repeated = build_suite(seed=17, examples_per_fact_count=4)
    other = build_suite(seed=29, examples_per_fact_count=4)
    assert manifest_sha256(first) == manifest_sha256(repeated)
    assert manifest_sha256(first) != manifest_sha256(other)


def test_invalid_generation_size_is_rejected() -> None:
    import pytest

    with pytest.raises(ValueError, match="positive"):
        build_suite(seed=17, examples_per_fact_count=0)


def test_all_prompts_fit_the_common_512_byte_context() -> None:
    suite = build_suite(seed=71, examples_per_fact_count=4)
    max_bytes = max(
        len(row.prompt.encode("utf-8")) for rows in suite.values() for row in rows
    )
    assert max_bytes <= 512


def test_format_ood_changes_only_serialization() -> None:
    suite = build_suite(seed=59, examples_per_fact_count=4)
    assignment = suite["assignment_ood"]
    formatted = suite["format_ood"]
    assert len(assignment) == len(formatted)
    for canonical, alternate in zip(assignment, formatted, strict=True):
        assert parse_prompt(canonical.prompt) == parse_prompt(alternate.prompt)
        assert canonical.target == alternate.target
        assert canonical.metadata["answerable"] == alternate.metadata["answerable"]
        assert canonical.metadata["target_index"] == alternate.metadata["target_index"]
        assert canonical.prompt.startswith("F:")
        assert alternate.prompt.startswith("FACTS[")


def test_train_and_heldout_unknown_query_pools_are_disjoint_and_balanced() -> None:
    for seed in (17, 29, 43):
        suite = build_suite(seed=seed, examples_per_fact_count=4)
        train_unknown = [
            row for row in suite["train"] if row.metadata["answerable"] == "false"
        ]
        heldout_unknown = [
            row for split in ("validation", "assignment_ood", "unseen_value_ood", "format_ood")
            for row in suite[split] if row.metadata["answerable"] == "false"
        ]
        train_pool = set(train_unknown[0].metadata["unknown_query_pool_vocab"].split(","))
        heldout_pool = set(heldout_unknown[0].metadata["unknown_query_pool_vocab"].split(","))
        assert train_pool.isdisjoint(heldout_pool)
        assert train_pool | heldout_pool == {
            f"K{index:03d}" for index in range(64)
        }
        assert {int(key[1:]) % 2 for key in train_pool} == {0, 1}
        assert {int(key[1:]) % 2 for key in heldout_pool} == {0, 1}
        assert {row.metadata["target_key"] for row in train_unknown}.issubset(train_pool)
        assert {row.metadata["target_key"] for row in heldout_unknown}.issubset(heldout_pool)
