from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from scripts.train_agi_100m_linear_attention import (
    load_model_candidate,
    steps_for_budget,
    validate_release_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_MANIFEST = (
    ROOT / "experiments/architecture-search/agi-100m-linear-attention-reference-v1.json"
)


def test_100m_training_candidate_matches_locked_manifest() -> None:
    manifest, candidate = load_model_candidate(MODEL_MANIFEST)
    assert candidate["family"] == "linear_attention"
    assert candidate["parameter_target"] == 100_000_000
    assert candidate["factors"]["feature_dim"] == 384
    assert candidate["factors"]["depth"] == 3
    assert candidate["factors"]["context"] == 2048
    assert manifest["parameter_accounting"]["formula_trainable_parameters"] == 99_971_370


def test_100m_training_budget_requires_exact_optimizer_update_divisibility() -> None:
    assert steps_for_budget(262_144, 1, 2048, 1) == 128
    assert steps_for_budget(262_144, 2, 1024, 1) == 128
    assert steps_for_budget(262_144, 1, 1024, 2) == 128
    with pytest.raises(ValueError, match="must be divisible"):
        steps_for_budget(100, 2, 64, 1)


def test_100m_training_release_gate_accepts_exact_hash_and_14_approvals(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "approved-corpus.bin"
    payload = bytes(range(256)) * 4
    corpus.write_bytes(payload)
    approvals = [f"approval-{index:02d}" for index in range(14)]
    manifest = {
        "status": "prepared",
        "target_bytes": len(payload),
        "actual_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "source_approvals": approvals,
    }
    manifest_path = tmp_path / "release-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    checked = validate_release_manifest(
        corpus,
        manifest_path,
        expected_target_bytes=len(payload),
        required_approvals=14,
    )
    assert checked["status"] == "verified"
    assert checked["sha256"] == manifest["sha256"]
    assert len(checked["source_approvals"]) == 14


def test_100m_training_release_gate_rejects_missing_source_approvals(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "unapproved-corpus.bin"
    payload = b"small fixture corpus"
    corpus.write_bytes(payload)
    manifest = {
        "status": "prepared",
        "target_bytes": len(payload),
        "actual_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "source_approvals": ["approval-01"],
    }
    manifest_path = tmp_path / "release-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="14 active source approvals"):
        validate_release_manifest(
            corpus,
            manifest_path,
            expected_target_bytes=len(payload),
            required_approvals=14,
        )
