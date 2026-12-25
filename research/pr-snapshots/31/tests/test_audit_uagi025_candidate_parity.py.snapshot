from __future__ import annotations

import pytest

from scripts.audit_uagi025_candidate_parity import audit_summaries


def _summary(model: str, seed: int, split: str, *, split_hash: str | None = None) -> dict:
    return {
        "track": "frozen_zero_shot_candidate_likelihood",
        "model_id": model,
        "model_revision": "rev-a",
        "dataset_seed": seed,
        "dataset_split": split,
        "dataset_generator_version": "uagi-025-dataset-v2",
        "dataset_split_sha256": split_hash or f"split-{seed}-{split}",
        "dataset_manifest_sha256": f"manifest-{seed}",
        "example_count": 12,
        "per_task": {
            "task_a": {"total": 6},
            "task_b": {"total": 6},
        },
    }


def _matrix() -> list[dict]:
    return [
        _summary(model, seed, split)
        for model in ("model/a", "model/b")
        for seed in (17, 29)
        for split in ("dev", "test")
    ]


def test_audit_accepts_complete_cross_model_matrix() -> None:
    report = audit_summaries(
        _matrix(),
        expected_seeds={17, 29},
        expected_splits={"dev", "test"},
    )
    assert report["status"] == "pass"
    assert report["model_count"] == 2
    assert report["summary_count"] == 8
    assert report["cross_model_parity_checks"] == 4


def test_audit_rejects_cross_model_split_hash_mismatch() -> None:
    rows = _matrix()
    rows[-1]["dataset_split_sha256"] = "wrong-hash"
    with pytest.raises(ValueError, match="split SHA-256"):
        audit_summaries(rows, expected_seeds={17, 29}, expected_splits={"dev", "test"})


def test_audit_rejects_missing_model_seed_split() -> None:
    rows = _matrix()[:-1]
    with pytest.raises(ValueError, match="incomplete model matrix"):
        audit_summaries(rows, expected_seeds={17, 29}, expected_splits={"dev", "test"})


def test_audit_rejects_revision_drift_and_duplicate_rows() -> None:
    rows = _matrix()
    rows[-1]["model_revision"] = "rev-b"
    with pytest.raises(ValueError, match="revision changed"):
        audit_summaries(rows, expected_seeds={17, 29}, expected_splits={"dev", "test"})

    rows = _matrix()
    rows.append(rows[0])
    with pytest.raises(ValueError, match="duplicate"):
        audit_summaries(rows, expected_seeds={17, 29}, expected_splits={"dev", "test"})
