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
            "source_registry_sha256": hashlib.sha256(registry_path.read_bytes()).hexdigest(),
            "mixture_sha256": hashlib.sha256(mixture_path.read_bytes()).hexdigest(),
            "source_approvals_sha256": hashlib.sha256(approval_path.read_bytes()).hexdigest(),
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
    assert checked["provenance"] == {
        field: hashlib.sha256(path.read_bytes()).hexdigest()
        for field, path in (
            ("release_manifest_sha256", release_path),
            ("source_registry_sha256", registry_path),
            ("mixture_sha256", mixture_path),
            ("source_approvals_sha256", approval_path),
            ("source_review_packet_sha256", review_path),
        )
    }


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
        ("source_registry_sha256", "0" * 64, "source_registry_sha256"),
        ("mixture_sha256", "0" * 64, "mixture_sha256"),
        ("source_approvals_sha256", "0" * 64, "source_approvals_sha256"),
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
    for processed_tokens in (1, 14.0, True):
        checkpoint["processed_tokens"] = processed_tokens
        with pytest.raises(ValueError, match="processed_tokens"):
            validate_checkpoint_contract(checkpoint, contract, 10)


def _tiny_training_args(tmp_path, monkeypatch, native):
    from scripts import train_agi_100m_linear_attention as trainer

    class TinyModel(torch.nn.Sequential):
        def __init__(self, candidate, **kwargs):
            super().__init__(
                torch.nn.Embedding(256, 8), torch.nn.Dropout(0.2),
                torch.nn.Linear(8, 256),
            )

        def count_parameters(self):
            return sum(p.numel() for p in self.parameters())

        def parameter_manifest(self):
            return {"solution": {"fixture": True}, "activation_checkpoint": False}

    corpus = tmp_path / "synthetic.bin"
    corpus.write_bytes(bytes(range(256)) * 512)
    manifest, _ = load_model_candidate(MODEL_MANIFEST)
    if native:
        # Exercise the real two-layer recurrent scan at width 32 and FFN width 64.
        manifest["architecture"].update(feature_dim=16, layer_count=2, context_length=16)
        manifest["target_trainable_parameters"] = 23_104
        manifest["source_candidate"] = "synthetic-recovery-fixture"
        manifest["parameter_accounting"]["formula_trainable_parameters"] = 23_104
    else:
        manifest["parameter_accounting"]["formula_trainable_parameters"] = 4352
        monkeypatch.setattr(trainer, "LinearAttentionFamilyModel", TinyModel)
    fixture = tmp_path / "tiny.json"
    fixture.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(trainer, "validate_release_manifest", lambda *_: {
        "sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "actual_bytes": corpus.stat().st_size,
        "release_manifest_path_label": "synthetic", "source_approvals": [],
        "provenance": {"fixture": "synthetic-recovery-test-only"},
    })
    monkeypatch.setattr(sys, "argv", [
        "train", "--device", "cpu", "--threads", "1", "--corpus", str(corpus),
        "--corpus-manifest", "synthetic", "--model-manifest", str(fixture),
        "--activation-checkpoint-chunk-size", "4",
        "--sequence-length", "16", "--gradient-accumulation-steps", "2",
        "--token-budget", "128", "--checkpoint-every", "2", "--eval-batches", "1",
    ])
    args = parse_args()
    return trainer, args


def _interrupt_worker(directory, native):
    import os

    with pytest.MonkeyPatch.context() as patch:
        trainer, args = _tiny_training_args(directory, patch, native)
        args.output_dir = directory / "interrupted"
        save = trainer._atomic_torch_save

        def exit_after_save(path, state):
            save(path, state)
            assert state["completed_steps"] == 2
            os._exit(73)  # No Python teardown or in-memory handoff.

        patch.setattr(trainer, "_atomic_torch_save", exit_after_save)
        trainer.run_training(args)


@pytest.mark.parametrize("native", [False, True], ids=["dropout", "linear-attention"])
@pytest.mark.parametrize("separate_process", [False, True], ids=["local", "process-exit"])
def test_interrupted_cpu_training_matches_continuous_run(
    tmp_path, monkeypatch, separate_process, native,
):
    """Check disk recovery and ensure the trainer does not replay completed steps."""
    import subprocess

    trainer, args = _tiny_training_args(tmp_path, monkeypatch, native)
    args.output_dir = tmp_path / "continuous"
    reference = trainer.run_training(args)
    filename = f"seed-{args.seed}-checkpoint.pt"
    expected = torch.load(args.output_dir / filename, weights_only=False)
    args.output_dir = tmp_path / "interrupted"
    save = trainer._atomic_torch_save

    class Interrupted(Exception):
        pass

    def stop_after_save(path, state):
        save(path, state)
        assert state["completed_steps"] == 2
        raise Interrupted

    if separate_process:
        worker = tmp_path / "worker"
        worker.mkdir()
        result = subprocess.run(
            [
                sys.executable, "-c",
                ("import runpy, sys, pathlib; "
                "runpy.run_path(sys.argv[1])['_interrupt_worker'](pathlib.Path(sys.argv[2]), int(sys.argv[3]))"),
                str(Path(__file__).resolve()), str(worker), str(int(native)),
            ],
            cwd=ROOT, timeout=90, check=False,
        )
        assert result.returncode == 73
        args.output_dir.mkdir()
        (worker / "interrupted" / filename).replace(args.output_dir / filename)
    else:
        with monkeypatch.context() as patch:
            patch.setattr(trainer, "_atomic_torch_save", stop_after_save)
            with pytest.raises(Interrupted):
                trainer.run_training(args)

    updates = []
    optimizer_for = trainer.optimizer_for

    def tracked_optimizer(*params, **kwargs):
        optimizer = optimizer_for(*params, **kwargs)
        optimizer.register_step_post_hook(lambda *_: updates.append(1))
        return optimizer

    monkeypatch.setattr(trainer, "optimizer_for", tracked_optimizer)
    args.resume_from = args.output_dir / filename
    args.output_dir = tmp_path / "resumed"
    resumed = trainer.run_training(args)
    assert len(updates) == 2
    actual = torch.load(args.output_dir / filename, weights_only=False)
    assert actual["completed_steps"] == 4
    assert actual["processed_tokens"] == 128
    assert actual["contract"]["corpus_provenance"] == expected["contract"]["corpus_provenance"]
    assert resumed["corpus"]["provenance"] == expected["contract"]["corpus_provenance"]
    assert actual["runtime_contract"] == expected["runtime_contract"]
    assert actual["runtime_contract"]["device_type"] == "cpu"
    assert actual["train_rng_state"] == expected["train_rng_state"]
    assert actual["last_loss"] == expected["last_loss"]
    for key in ("model_state_dict", "optimizer_state_dict", "torch_rng_state"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    for key in ("validation", "test"):
        assert resumed[key]["bits_per_byte"] == reference[key]["bits_per_byte"]

    # A completed run may be remounted on the next session. Never replay it.
    args.resume_from = args.output_dir / filename
    args.output_dir = tmp_path / "already-complete"
    updates.clear()
    complete = trainer.run_training(args)
    assert not updates
    for key in ("validation", "test"):
        assert complete[key]["bits_per_byte"] == reference[key]["bits_per_byte"]


    # Refuse to claim deterministic replay when checkpoint metadata drifted.
    actual["runtime_contract"]["threads"] += 1
    bad_runtime_checkpoint = tmp_path / "runtime-drift.pt"
    torch.save(actual, bad_runtime_checkpoint)
    args.resume_from = bad_runtime_checkpoint
    args.output_dir = tmp_path / "runtime-drift"
    with pytest.raises(ValueError, match="runtime contract"):
        trainer.run_training(args)
    assert not updates


    # Byte-identical data is insufficient when its release/approval evidence changed.
    actual["runtime_contract"] = expected["runtime_contract"]
    actual["contract"]["corpus_provenance"] = {"fixture": "tampered"}
    torch.save(actual, bad_runtime_checkpoint)
    with pytest.raises(ValueError, match="corpus or training configuration"):
        trainer.run_training(args)
    assert not updates
