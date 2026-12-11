from __future__ import annotations

import pytest

from scripts.aggregate_uagi025_candidate_runs import aggregate_summaries, summarize


def _summary(seed: int, accuracy: float, revision: str = "abc") -> dict:
    return {
        "track": "frozen_zero_shot_candidate_likelihood",
        "model_id": "example/model",
        "model_revision": revision,
        "dataset_seed": seed,
        "dataset_split": "test",
        "dataset_generator_version": "uagi-025-dataset-v2",
        "dataset_split_sha256": f"hash-{seed}",
        "example_count": 48,
        "candidate_ranking_accuracy": accuracy,
        "mean_best_valid_rank": 2.0 + accuracy,
        "per_task": {
            "grid_planning": {
                "total": 8,
                "candidate_ranking_accuracy": accuracy / 2,
                "mean_best_valid_rank": 2.0,
            }
        },
    }


def test_summarize_uses_student_t_interval_for_three_seeds() -> None:
    result = summarize([0.4, 0.5, 0.6])
    assert result["n_seeds"] == 3
    assert result["mean"] == pytest.approx(0.5)
    assert result["ci95_method"] == "Student-t"
    assert result["ci95_low"] < 0.4
    assert result["ci95_high"] > 0.6


def test_aggregate_summaries_groups_by_model_revision_and_split() -> None:
    report = aggregate_summaries([
        _summary(17, 0.4), _summary(29, 0.5), _summary(43, 0.6),
    ])
    assert report["model_split_groups"] == 1
    row = report["results"][0]
    assert row["seeds"] == [17, 29, 43]
    assert row["candidate_ranking_accuracy"]["mean"] == pytest.approx(0.5)
    assert row["per_task"]["grid_planning"]["examples_per_seed"] == 8
    assert row["split_sha256_by_seed"]["29"] == "hash-29"


def test_aggregate_rejects_duplicate_seed_and_revision_mismatch() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_summaries([_summary(17, 0.4), _summary(17, 0.5)])
    revision_groups = aggregate_summaries([
        _summary(17, 0.4), _summary(29, 0.5, "different")
    ])
    assert revision_groups["model_split_groups"] == 2
