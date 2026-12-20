from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from scripts.train_agi_100m_linear_attention import (
    load_model_candidate,
    parse_args,
    steps_for_budget,
    validate_release_manifest,
)

from scripts.validate_source_review_decisions import git_blob_sha1

ROOT = Path(__file__).resolve().parents[1]
MODEL_MANIFEST = (
    ROOT / "experiments/architecture-search/agi-100m-linear-attention-reference-v1.json"
)


def _write_release_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path, Path, bytes]:
    """Construct a wholly synthetic evidence-bound release in the test directory."""
    payload = bytes(index % 256 for index in range(1_400))
    corpus = tmp_path / "approved-corpus.bin"
    corpus.write_bytes(payload)
    sources = []
    allocations = []
    source_stats = {}
    approvals = []
    approved_rows = []
    reviewed_rows = []
    for index in range(14):
        source_id = f"source-{index:02d}"
        dataset_id = f"org/dataset-{index:02d}"
        revision = f"{index:040x}"
        approval_id = f"approval-{index:02d}"
        source = {
            "source_id": source_id,
            "dataset_id": dataset_id,
            "revision": revision,
            "config": "default",
            "split": "train",
            "category": "toy",
            "access_status": "public",
            "license_status": "synthetic_fixture",
            "dataset_license": "fixture-only",
            "record_license_required": False,
            "allowed_record_licenses": [],
            "required_fields": ["text"],
            "required_domain_label": None,
        }
        evidence = {
            "approval_id": approval_id,
            "reviewer": "fixture-reviewer",
            "reviewed_at": "2026-12-18T00:00:00Z",
            "source_card_url": "https://example.invalid/card",
            "license_terms_url": "https://example.invalid/license",
            "license_basis": "synthetic fixture, no real approval",
            "permitted_use": "synthetic test only",
            "decision_rationale": "synthetic fixture",
            "evidence_snapshot_uri": "https://example.invalid/evidence",
            "evidence_snapshot_sha256": f"{index:064x}",
        }
        sources.append(source)
        allocations.append({"source_id": source_id, "target_bytes": 100})
        source_stats[source_id] = {
            "category": "toy",
            "target_bytes": 100,
            "written_bytes": 100,
            "dataset_id": dataset_id,
            "revision": revision,
            "approval_id": approval_id,
            "approval_evidence_snapshot_sha256": evidence["evidence_snapshot_sha256"],
            "approval_evidence_snapshot_uri": evidence["evidence_snapshot_uri"],
            "source_card_url": evidence["source_card_url"],
            "license_terms_url": evidence["license_terms_url"],
        }
        approvals.append(approval_id)
        approved_rows.append({
            **evidence,
            **{key: source[key] for key in ("source_id", "dataset_id", "revision", "config", "split")},
            "decision": "approved",
        })
        reviewed_rows.append({
            **source,
            "target_bytes": 100,
            "decision": "approved",
            "review": evidence,
        })

    approval_path = tmp_path / "approvals.json"
    approval_path.write_text(
        json.dumps({"approved_sources": approved_rows}),
        encoding="utf-8",
    )
    registry_path = tmp_path / "source-registry.json"
    registry_path.write_text(
        json.dumps({"schema_version": "registry-v1", "sources": sources}),
        encoding="utf-8",
    )
    mixture_path = tmp_path / "mixture.json"
    mixture_path.write_text(
        json.dumps({
            "schema_version": "mixture-v1",
            "categories": [{"category": "toy", "allocations": allocations}],
        }),
        encoding="utf-8",
    )
    review_path = tmp_path / "source-review.json"
    review_path.write_text(
        json.dumps({
            "schema_version": "agi-corpus-source-review-decisions-v1",
            "source_registry_git_blob_sha1": git_blob_sha1(registry_path),
            "mixture_git_blob_sha1": git_blob_sha1(mixture_path),
            "active_sources": reviewed_rows,
            "excluded_sources": [],
        }),
        encoding="utf-8",
    )
    release_path = tmp_path / "release-manifest.json"
    release_path.write_text(
        json.dumps({
            "status": "prepared",
            "target_bytes": len(payload),
            "actual_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "source_registry_version": "registry-v1",
            "mixture_version": "mixture-v1",
            "source_approvals": approvals,
            "source_stats": source_stats,
            "source_review_packet_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
            "source_review_packet_git_blob_sha1": git_blob_sha1(review_path),
            "source_review_audit_schema": "agi-corpus-source-review-audit-v1",
        }),
        encoding="utf-8",
    )
    return corpus, release_path, registry_path, mixture_path, approval_path, review_path, payload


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


def test_100m_training_release_gate_checks_all_pins_quotas_and_hash(
    tmp_path: Path,
) -> None:
    corpus, release_path, registry_path, mixture_path, approval_path, review_path, payload = _write_release_fixture(
        tmp_path
    )
    checked = validate_release_manifest(
        corpus,
        release_path,
        expected_target_bytes=len(payload),
        required_approvals=14,
        registry_path=registry_path,
        mixture_path=mixture_path,
        approvals_path=approval_path,
        review_packet_path=review_path,
    )
    assert checked["status"] == "verified"
    assert checked["sha256"] == hashlib.sha256(payload).hexdigest()
    assert len(checked["source_approvals"]) == 14
    assert len(checked["active_source_ids"]) == 14


def test_100m_training_release_gate_rejects_missing_source_approvals(
    tmp_path: Path,
) -> None:
    corpus, release_path, registry_path, mixture_path, approval_path, review_path, _ = _write_release_fixture(tmp_path)
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release["source_approvals"] = ["approval-00"]
    release_path.write_text(json.dumps(release), encoding="utf-8")

    with pytest.raises(ValueError, match="14 active source approvals"):
        validate_release_manifest(
            corpus,
            release_path,
            expected_target_bytes=1_400,
            required_approvals=14,
            registry_path=registry_path,
            mixture_path=mixture_path,
            approvals_path=approval_path,
            review_packet_path=review_path,
        )


def test_100m_training_release_gate_rejects_stale_source_revision(
    tmp_path: Path,
) -> None:
    corpus, release_path, registry_path, mixture_path, approval_path, review_path, _ = _write_release_fixture(tmp_path)
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release["source_stats"]["source-00"]["revision"] = "unpinned-revision"
    release_path.write_text(json.dumps(release), encoding="utf-8")

    with pytest.raises(ValueError, match="pinned revision"):
        validate_release_manifest(
            corpus,
            release_path,
            expected_target_bytes=1_400,
            required_approvals=14,
            registry_path=registry_path,
            mixture_path=mixture_path,
            approvals_path=approval_path,
            review_packet_path=review_path,
        )


def test_100m_training_release_gate_rejects_unapproved_review_decision(
    tmp_path: Path,
) -> None:
    corpus, release_path, registry_path, mixture_path, approval_path, review_path, _ = (
        _write_release_fixture(tmp_path)
    )
    approvals = json.loads(approval_path.read_text(encoding="utf-8"))
    approvals["approved_sources"][0]["decision"] = "pending"
    approval_path.write_text(json.dumps(approvals), encoding="utf-8")

    with pytest.raises(ValueError, match="source review evidence gate failed"):
        validate_release_manifest(
            corpus,
            release_path,
            expected_target_bytes=1_400,
            required_approvals=14,
            registry_path=registry_path,
            mixture_path=mixture_path,
            approvals_path=approval_path,
            review_packet_path=review_path,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("source_review_packet_sha256", "0" * 64, "packet SHA-256"),
        ("source_review_packet_git_blob_sha1", "0" * 40, "packet Git blob SHA-1"),
        ("source_review_audit_schema", "stale-audit", "audit schema"),
    ],
)
def test_100m_training_release_gate_rejects_review_fingerprint_drift(
    tmp_path: Path, field: str, value: str, message: str,
) -> None:
    corpus, release_path, registry_path, mixture_path, approval_path, review_path, _ = (
        _write_release_fixture(tmp_path)
    )
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release[field] = value
    release_path.write_text(json.dumps(release), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        validate_release_manifest(
            corpus,
            release_path,
            expected_target_bytes=1_400,
            required_approvals=14,
            registry_path=registry_path,
            mixture_path=mixture_path,
            approvals_path=approval_path,
            review_packet_path=review_path,
        )


def test_100m_training_release_gate_rejects_mismatched_source_evidence(
    tmp_path: Path,
) -> None:
    corpus, release_path, registry_path, mixture_path, approval_path, review_path, _ = (
        _write_release_fixture(tmp_path)
    )
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release["source_stats"]["source-00"]["approval_evidence_snapshot_sha256"] = "f" * 64
    release_path.write_text(json.dumps(release), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match approval evidence"):
        validate_release_manifest(
            corpus,
            release_path,
            expected_target_bytes=1_400,
            required_approvals=14,
            registry_path=registry_path,
            mixture_path=mixture_path,
            approvals_path=approval_path,
            review_packet_path=review_path,
        )


def test_100m_training_cli_requires_explicit_token_budget(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_agi_100m_linear_attention.py", "--corpus", "fixture.bin"],
    )
    with pytest.raises(SystemExit) as captured:
        parse_args()
    assert captured.value.code == 2


def test_100m_training_cli_accepts_explicit_full_pretraining_budget(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_agi_100m_linear_attention.py",
            "--corpus",
            "corpus.bin",
            "--token-budget",
            "1999998976",
        ],
    )
    args = parse_args()
    assert args.token_budget == 1_999_998_976


def test_checkpoint_contract_accepts_resume_and_rejects_drift() -> None:
    from scripts.train_agi_100m_linear_attention import validate_checkpoint_contract

    contract = {
        "corpus_sha256": "a" * 64, "seed": 17,
        "batch_size": 1, "sequence_length": 2,
        "gradient_accumulation_steps": 1,
    }
    checkpoint = {
        "schema_version": "agi-100m-linear-attention-checkpoint-v1",
        "contract": contract,
        "completed_steps": 7,
        "processed_tokens": 14,
        "model_state_dict": {},
        "optimizer_state_dict": {},
        "train_rng_state": (),
        "torch_rng_state": torch.get_rng_state(),
    }
    assert validate_checkpoint_contract(checkpoint, contract, 10) == 7
    with pytest.raises(ValueError, match="contract"):
        validate_checkpoint_contract(checkpoint, {**contract, "seed": 29}, 10)
    with pytest.raises(ValueError, match="outside"):
        validate_checkpoint_contract(checkpoint, contract, 6)
    checkpoint["completed_steps"] = 11
    with pytest.raises(ValueError, match="outside"):
        validate_checkpoint_contract(checkpoint, contract, 10)
    checkpoint["completed_steps"] = 7
    checkpoint["processed_tokens"] = 1
    with pytest.raises(ValueError, match="processed_tokens"):
        validate_checkpoint_contract(checkpoint, contract, 10)
