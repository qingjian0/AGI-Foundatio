from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

from agi_ai.lm100m.document_mixture_sampler import DocumentAwareCategoryMixtureSampler
from scripts.pretrain_lm100m import main as pretrain_main


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_document_manifest(root: Path, split: str = "train") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    source_id = "fixture/document-source"
    revision = "revision-1"
    category = "zh-general"
    register_path = root / "source-review.json"
    register_path.write_text(
        json.dumps(
            {
                source_id: {
                    "source_id": source_id,
                    "license": "MIT",
                    "license_review_status": "verified",
                    "reviewed_by": "fixture-reviewer",
                    "dataset_revision": revision,
                    "configs": ["default-config"],
                }
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    token_path = root / f"{split}.pt"
    tokens = torch.tensor([3] * 4 + [11] * 32 + [22] * 32, dtype=torch.int32)
    torch.save(tokens, token_path)

    index_path = root / f"{split}.docs.jsonl"
    records = []
    bounds = [(0, 4), (4, 36), (36, 68)]
    for document_index, (start, end) in enumerate(bounds):
        records.append(
            {
                "document_index": document_index,
                "source_id": source_id,
                "config": "default-config",
                "dataset_revision": revision,
                "declared_license": "MIT",
                "license_review_status": "verified",
                "primary_category": category,
                "split": split,
                "token_start": start,
                "token_end_exclusive": end,
            }
        )
    index_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )

    token_manifest_path = root / f"{split}.manifest.json"
    token_manifest_path.write_text(
        json.dumps(
            {
                "split": split,
                "tokens": int(tokens.numel()),
                "documents": len(records),
                "dtype": "int32",
                "storage_format": "torch",
                "tokenizer_sha256": "a" * 64,
                "token_id_min": 3,
                "token_id_max": 22,
                "output_sha256": _sha256(token_path),
                "document_index": str(index_path),
                "document_index_sha256": _sha256(index_path),
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    mixture_manifest = {
        "schema_version": "agi100m-category-mixture-manifest-v1",
        "tokenizer_sha256": "a" * 64,
        "source_review_register": {
            "path": register_path.name,
            "sha256": _sha256(register_path),
        },
        "categories": {
            category: {
                "weight": 1.0,
                "shards": [
                    {
                        "source_id": source_id,
                        "dataset_revision": revision,
                        "config": "default-config",
                        "declared_license": "MIT",
                        "split": split,
                        "tokens_path": token_path.name,
                        "token_manifest_path": token_manifest_path.name,
                        "token_manifest_sha256": _sha256(token_manifest_path),
                        "storage_format": "torch",
                    }
                ],
            }
        },
    }
    manifest_path = root / f"{split}-mixture.json"
    manifest_path.write_text(json.dumps(mixture_manifest, sort_keys=True), encoding="utf-8")
    return manifest_path


def test_samples_never_cross_document_boundaries_or_use_short_documents(tmp_path: Path) -> None:
    sampler = DocumentAwareCategoryMixtureSampler(
        _build_document_manifest(tmp_path), require_document_index=True
    )
    batch, categories = sampler.sample_batch(256, 16, torch.device("cpu"))
    assert categories == ["zh-general"] * 256
    assert sampler.unique_tokens["zh-general"] == 64
    assert sampler.metrics()["zh-general"]["unique_tokens"] == 64
    for row in batch:
        values = torch.unique(row)
        assert values.numel() == 1
        assert int(values.item()) in {11, 22}


def test_document_sampler_restores_exact_next_batch(tmp_path: Path) -> None:
    manifest = _build_document_manifest(tmp_path)
    sampler = DocumentAwareCategoryMixtureSampler(manifest, seed=91, require_document_index=True)
    sampler.sample_batch(7, 16, torch.device("cpu"))
    saved = sampler.state_dict()
    expected, expected_categories = sampler.sample_batch(32, 16, torch.device("cpu"))

    resumed = DocumentAwareCategoryMixtureSampler(
        manifest, seed=999, require_document_index=True
    )
    resumed.load_state_dict(saved)
    actual, actual_categories = resumed.sample_batch(32, 16, torch.device("cpu"))
    torch.testing.assert_close(actual, expected)
    assert actual_categories == expected_categories
    assert resumed.metrics() == sampler.metrics()


def test_document_sampler_rejects_tampered_index(tmp_path: Path) -> None:
    manifest = _build_document_manifest(tmp_path)
    index_path = tmp_path / "train.docs.jsonl"
    index_path.write_text(index_path.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    try:
        DocumentAwareCategoryMixtureSampler(manifest, require_document_index=True)
    except ValueError as error:
        assert "SHA-256 mismatch" in str(error)
    else:
        raise AssertionError("tampered document index must be rejected")


def test_document_sampler_requires_indexes_for_all_shards(tmp_path: Path) -> None:
    manifest = _build_document_manifest(tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    token_manifest = tmp_path / "train.manifest.json"
    metadata = json.loads(token_manifest.read_text(encoding="utf-8"))
    metadata.pop("document_index")
    metadata.pop("document_index_sha256")
    token_manifest.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
    shard = payload["categories"]["zh-general"]["shards"][0]
    shard["token_manifest_sha256"] = _sha256(token_manifest)
    manifest.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    try:
        DocumentAwareCategoryMixtureSampler(manifest, require_document_index=True)
    except ValueError as error:
        assert "requires a document index" in str(error)
    else:
        raise AssertionError("document-index requirement must be enforced")



def test_pretraining_uses_document_indexes_and_resumes(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    train_manifest = _build_document_manifest(data_dir, "train")
    validation_manifest = _build_document_manifest(data_dir, "validation")
    checkpoint = tmp_path / "document-pretrain.pt"
    arguments = [
        "pretrain_lm100m.py",
        "--mixture-manifest", str(train_manifest),
        "--validation-mixture-manifest", str(validation_manifest),
        "--checkpoint", str(checkpoint),
        "--steps", "1",
        "--total-steps", "3",
        "--batch-size", "2",
        "--sequence-length", "16",
        "--eval-interval", "1",
        "--eval-batches", "1",
        "--small-model",
        "--device", "cpu",
        "--require-document-index",
    ]

    monkeypatch.setattr(sys, "argv", arguments)
    pretrain_main()
    first = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert first["step"] == 1
    assert first["training_document_sampling_mode"] == "document-contained"
    assert first["mixture_sampler"]["document_aware"] is True
    assert first["mixture_sampler"]["document_index_hashes"] == {
        "zh-general:0": _sha256(data_dir / "train.docs.jsonl")
    }
    assert first["mixture_sampler"]["sampled_tokens"]["zh-general"] == 30

    monkeypatch.setattr(sys, "argv", arguments + ["--resume"])
    pretrain_main()
    resumed = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert resumed["step"] == 2
    assert resumed["training_document_sampling_mode"] == "document-contained"
    assert resumed["mixture_sampler"]["sampled_tokens"]["zh-general"] == 60


def test_pretraining_applies_mixture_schedule_across_checkpoint_resume(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir = tmp_path / "data"
    train_manifest = _build_document_manifest(data_dir, "train")
    schedule_path = tmp_path / "mixture-schedule.json"
    schedule = {
        "schema_version": "agi100m-mixture-schedule-v1",
        "status": "candidate_schedule_only_not_training_approval",
        "mixture_manifest_sha256": _sha256(train_manifest),
        "switch_points": [
            {
                "at_tokens": 0,
                "category_weights": {"zh-general": 1.0},
                "max_l1_change": 2.0,
            },
            {
                "at_tokens": 60,
                "category_weights": {"zh-general": 1.0},
                "max_l1_change": 0.1,
            },
        ],
    }
    schedule_path.write_text(json.dumps(schedule, sort_keys=True), encoding="utf-8")
    checkpoint = tmp_path / "scheduled-pretrain.pt"
    arguments = [
        "pretrain_lm100m.py",
        "--mixture-manifest", str(train_manifest),
        "--mixture-schedule", str(schedule_path),
        "--checkpoint", str(checkpoint),
        "--steps", "1",
        "--total-steps", "3",
        "--batch-size", "2",
        "--sequence-length", "16",
        "--small-model",
        "--device", "cpu",
        "--require-document-index",
    ]

    monkeypatch.setattr(sys, "argv", arguments)
    pretrain_main()
    first = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert first["step"] == 1
    assert first["tokens_seen"] == 30
    assert first["mixture_schedule_sha256"] == _sha256(schedule_path)
    assert first["mixture_schedule_index"] == 1
    assert first["mixture_schedule_applied_prefix"] == [schedule["switch_points"][0]]

    monkeypatch.setattr(sys, "argv", arguments + ["--resume"])
    pretrain_main()
    resumed = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert resumed["step"] == 2
    assert resumed["tokens_seen"] == 60
    assert resumed["mixture_schedule_sha256"] == _sha256(schedule_path)
    assert resumed["mixture_schedule_index"] == 2
    assert resumed["mixture_schedule_applied_prefix"] == schedule["switch_points"]
