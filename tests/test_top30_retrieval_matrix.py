"""Tests for the shared Top-30 autoregressive retrieval benchmark."""
from __future__ import annotations

from scripts.top30_retrieval_dataset_v1 import (
    build_suite,
    manifest_sha256,
    parse_prompt,
    symbolic_lookup,
)


def test_all_splits_have_expected_size_and_oracle_contract() -> None:
    suite = build_suite(seed=17, examples_per_fact_count=4)
    assert len(suite["train"]) == 48
    for split in ("assignment_ood", "key_ood", "format_ood", "unknown_ood"):
        assert len(suite[split]) == 24
    for rows in suite.values():
        assert all(symbolic_lookup(row) == row.target for row in rows)


def test_assignment_ood_reuses_keys_but_not_key_value_pairs() -> None:
    suite = build_suite(seed=29, examples_per_fact_count=4)
    train = [row for row in suite["train"] if row.metadata["answerable"] == "true"]
    train_pairs = {
        pair for row in train for pair in row.metadata["assignment_hashes"].split(",")
    }
    ood_pairs = {
        pair for row in suite["assignment_ood"]
        for pair in row.metadata["assignment_hashes"].split(",")
    }
    train_keys = {key for row in train for key, _ in parse_prompt(row.prompt)[0]}
    ood_keys = {key for row in suite["assignment_ood"] for key, _ in parse_prompt(row.prompt)[0]}
    assert train_pairs.isdisjoint(ood_pairs)
    assert train_keys == ood_keys


def test_unknown_train_and_heldout_keys_are_disjoint_and_absent() -> None:
    suite = build_suite(seed=43, examples_per_fact_count=4)
    train_unknown = [row for row in suite["train"] if row.metadata["answerable"] == "false"]
    train_queries = {parse_prompt(row.prompt)[1] for row in train_unknown}
    heldout_queries = {parse_prompt(row.prompt)[1] for row in suite["unknown_ood"]}
    assert len(train_queries) == 24
    assert len(heldout_queries) == 24
    assert train_queries.isdisjoint(heldout_queries)
    train_fact_vocab = {
        key for row in suite["train"] if row.metadata["answerable"] == "true"
        for key, _ in parse_prompt(row.prompt)[0]
    }
    heldout_fact_vocab = {
        key for row in suite["assignment_ood"]
        for key, _ in parse_prompt(row.prompt)[0]
    }
    assert train_queries.issubset(train_fact_vocab)
    assert heldout_queries.issubset(heldout_fact_vocab)
    assert len(train_queries) == len(heldout_queries) == 24
    for row in train_unknown + suite["unknown_ood"]:
        facts, query = parse_prompt(row.prompt)
        assert query not in {key for key, _ in facts}
        assert row.target == "UNKNOWN"


def test_dataset_manifest_is_deterministic_for_seed() -> None:
    assert manifest_sha256(build_suite(17, 4)) == manifest_sha256(build_suite(17, 4))
    assert manifest_sha256(build_suite(17, 4)) != manifest_sha256(build_suite(29, 4))


def test_prompt_lengths_fit_common_context() -> None:
    suite = build_suite(seed=17, examples_per_fact_count=4)
    maximum = max(len(row.prompt.encode("utf-8")) for rows in suite.values() for row in rows)
    assert maximum <= 512


def test_small_candidate_training_smoke() -> None:
    from scripts.run_top30_retrieval_matrix import run_candidate

    result = run_candidate(
        candidate_id="HIE-005",
        catalog="v1",
        seeds=(17,),
        steps=1,
        batch_size=4,
    )
    assert result["status"] == "COMPLETED"
    assert result["actual_parameter_count"] == result["compiled_parameter_count"]
    assert set(result["aggregate"]) == {
        "assignment_ood", "key_ood", "format_ood", "unknown_ood"
    }
