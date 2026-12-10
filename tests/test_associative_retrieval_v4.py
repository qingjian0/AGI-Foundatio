from __future__ import annotations

from collections import defaultdict

import pytest

from agi_ai.associative_retrieval_stats import cluster_bootstrap_mean_ci
from agi_ai.associative_retrieval_v4 import build_associative_retrieval_splits_v4
from agi_ai.symbolic_oracle import solve_example


def test_v4_uses_requested_number_of_independent_ood_maps() -> None:
    train, evaluations = build_associative_retrieval_splits_v4(17, 8, 64, 8)
    assert len(train) == 24
    for length, examples in evaluations.items():
        groups = defaultdict(list)
        for item in examples:
            groups[item.metadata["map_id"]].append(item)
        assert len(groups) == 64
        assert all(len(group) == 8 for group in groups.values())
        assert all(len(group) <= length for group in groups.values())


def test_v4_hashes_are_unique_and_train_ood_content_is_disjoint() -> None:
    train, evaluations = build_associative_retrieval_splits_v4(29, 8, 64, 8)
    train_hashes = {item.metadata["map_sha256"] for item in train}
    for examples in evaluations.values():
        hashes = {item.metadata["map_sha256"] for item in examples}
        assert len(hashes) == 64
        assert train_hashes.isdisjoint(hashes)


def test_v4_samples_distinct_keys_and_oracle_solves() -> None:
    _, evaluations = build_associative_retrieval_splits_v4(31, 8, 4, 6)
    for length, examples in evaluations.items():
        groups = defaultdict(list)
        for item in examples:
            groups[item.metadata["map_id"]].append(item)
        for group in groups.values():
            assert len({item.metadata["query_key"] for item in group}) == 6
            assert all(solve_example(item) == item.target for item in group)


def test_cluster_bootstrap_resamples_whole_map_scores() -> None:
    result = cluster_bootstrap_mean_ci([0.0, 1.0], seed=7, replicates=500)
    assert result["clusters"] == 2
    assert result["mean"] == 0.5
    assert result["ci95_low"] <= 0.5 <= result["ci95_high"]


def test_cluster_bootstrap_rejects_too_few_replicates() -> None:
    with pytest.raises(ValueError, match="at least 100"):
        cluster_bootstrap_mean_ci([0.5], replicates=99)
