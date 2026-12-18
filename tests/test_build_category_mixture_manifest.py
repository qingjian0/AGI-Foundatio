from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import pytest
import torch

from agi_ai.lm100m.document_mixture_sampler import DocumentAwareCategoryMixtureSampler
from scripts.build_category_mixture_manifest import build_category_mixture_manifest


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root: Path, status: str = "verified") -> tuple[Any, ...]:
    root.mkdir(parents=True, exist_ok=True)
    source_id = "fixture/source"
    category = "zh-general"
    revision = "rev-1"

    tokenizer = root / "tokenizer.model"
    tokenizer.write_bytes(b"tokenizer")
    tokens = root / "train.bin"
    tokens.write_bytes(struct.pack("<4i", 1, 2, 3, 4))

    index = root / "train.docs.jsonl"
    row = {
        "document_index": 0,
        "source_id": source_id,
        "config": "default-config",
        "dataset_revision": revision,
        "declared_license": "MIT",
        "license_review_status": "verified",
        "primary_category": category,
        "split": "train",
        "token_start": 0,
        "token_end_exclusive": 4,
    }
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")

    token_manifest = root / "train.manifest.json"
    token_manifest.write_text(
        json.dumps(
            {
                "split": "train",
                "tokens": 4,
                "documents": 1,
                "token_id_min": 1,
                "token_id_max": 4,
                "dtype": "int32",
                "byte_order": "little",
                "token_file_bytes": tokens.stat().st_size,
                "tokenizer_sha256": sha(tokenizer),
                "output_sha256": sha(tokens),
                "document_index": str(index),
                "document_index_sha256": sha(index),
                "storage_format": "raw-int32-le",
            }
        ),
        encoding="utf-8",
    )

    register = {
        source_id: {
            "license": "MIT",
            "license_review_status": status,
            "reviewed_by": "fixture-reviewer",
            "dataset_revision": revision,
            "configs": ["default-config"],
        }
    }
    register_path = root / "source-register.json"
    register_path.write_text(json.dumps(register), encoding="utf-8")

    config = {
        "categories": [
            {
                "id": category,
                "weight": 1.0,
                "source": source_id,
                "config": None,
                "revision": revision,
            }
        ]
    }
    shard_map = {
        category: [
            {
                "tokens_path": tokens.name,
                "token_manifest_path": token_manifest.name,
            }
        ]
    }
    shard_map_path = root / "shards.json"
    shard_map_path.write_text(json.dumps(shard_map), encoding="utf-8")
    return config, register, register_path, tokenizer, shard_map, shard_map_path


def build(root: Path, status: str = "verified") -> dict[str, Any]:
    config, register, register_path, tokenizer, shard_map, shard_map_path = fixture(
        root, status
    )
    return build_category_mixture_manifest(
        mixture_config=config,
        source_register=register,
        source_register_path=register_path,
        tokenizer_path=tokenizer,
        shard_map=shard_map,
        shard_map_path=shard_map_path,
        split="train",
    )


def test_builds_runtime_compatible_manifest(tmp_path: Path) -> None:
    result = build(tmp_path)
    assert result["schema_version"] == "agi100m-category-mixture-manifest-v1"
    shard = result["categories"]["zh-general"]["shards"][0]
    assert shard["source_id"] == "fixture/source"
    assert shard["dataset_revision"] == "rev-1"
    assert shard["storage_format"] == "raw-int32"
    assert len(shard["token_manifest_sha256"]) == 64
    assert result["shard_map"]["sha256"] == sha(tmp_path / "shards.json")

    manifest_path = tmp_path / "mixture-manifest.json"
    manifest_path.write_text(json.dumps(result), encoding="utf-8")
    sampler = DocumentAwareCategoryMixtureSampler(
        manifest_path,
        require_document_index=True,
        require_disk_backed_tokens=True,
        verify_token_sha256=True,
    )
    batch, categories = sampler.sample_batch(1, 4, torch.device("cpu"))
    assert categories == ["zh-general"]
    assert batch.tolist() == [[1, 2, 3, 4]]



def test_source_register_object_must_match_hashed_file(tmp_path: Path) -> None:
    config, register, register_path, tokenizer, shard_map, shard_map_path = fixture(tmp_path)
    register["fixture/source"]["license"] = "Apache-2.0"

    with pytest.raises(ValueError, match="source_register content differs"):
        build_category_mixture_manifest(
            mixture_config=config,
            source_register=register,
            source_register_path=register_path,
            tokenizer_path=tokenizer,
            shard_map=shard_map,
            shard_map_path=shard_map_path,
            split="train",
        )


def test_shard_map_object_must_match_hashed_file(tmp_path: Path) -> None:
    config, register, register_path, tokenizer, shard_map, shard_map_path = fixture(tmp_path)
    shard_map["zh-general"][0]["tokens_path"] = "untracked.bin"

    with pytest.raises(ValueError, match="shard_map content differs"):
        build_category_mixture_manifest(
            mixture_config=config,
            source_register=register,
            source_register_path=register_path,
            tokenizer_path=tokenizer,
            shard_map=shard_map,
            shard_map_path=shard_map_path,
            split="train",
        )


def test_document_index_must_cover_every_token(tmp_path: Path) -> None:
    config, register, register_path, tokenizer, shard_map, shard_map_path = fixture(tmp_path)
    index = tmp_path / "train.docs.jsonl"
    row = json.loads(index.read_text(encoding="utf-8"))
    row["token_end_exclusive"] = 3
    index.write_text(json.dumps(row) + "\\n", encoding="utf-8")

    token_manifest = tmp_path / "train.manifest.json"
    metadata = json.loads(token_manifest.read_text(encoding="utf-8"))
    metadata["document_index_sha256"] = sha(index)
    token_manifest.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="does not cover the full token shard"):
        build_category_mixture_manifest(
            mixture_config=config,
            source_register=register,
            source_register_path=register_path,
            tokenizer_path=tokenizer,
            shard_map=shard_map,
            shard_map_path=shard_map_path,
            split="train",
        )

def test_pending_source_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not rights-verified"):
        build(tmp_path, "pending")


def test_wrong_category_in_document_index_is_rejected(tmp_path: Path) -> None:
    config, register, register_path, tokenizer, shard_map, shard_map_path = fixture(tmp_path)
    index = tmp_path / "train.docs.jsonl"
    row = json.loads(index.read_text(encoding="utf-8"))
    row["primary_category"] = "science-tech"
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")

    token_manifest = tmp_path / "train.manifest.json"
    metadata = json.loads(token_manifest.read_text(encoding="utf-8"))
    metadata["document_index_sha256"] = sha(index)
    token_manifest.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="mismatched primary_category"):
        build_category_mixture_manifest(
            mixture_config=config,
            source_register=register,
            source_register_path=register_path,
            tokenizer_path=tokenizer,
            shard_map=shard_map,
            shard_map_path=shard_map_path,
            split="train",
        )


def test_blank_document_index_line_is_rejected(tmp_path: Path) -> None:
    config, register, register_path, tokenizer, shard_map, shard_map_path = fixture(tmp_path)
    index = tmp_path / "train.docs.jsonl"
    index.write_text(index.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    token_manifest = tmp_path / "train.manifest.json"
    metadata = json.loads(token_manifest.read_text(encoding="utf-8"))
    metadata["document_index_sha256"] = sha(index)
    token_manifest.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="blank line"):
        build_category_mixture_manifest(
            mixture_config=config,
            source_register=register,
            source_register_path=register_path,
            tokenizer_path=tokenizer,
            shard_map=shard_map,
            shard_map_path=shard_map_path,
            split="train",
        )


def test_non_object_document_index_row_is_rejected(tmp_path: Path) -> None:
    config, register, register_path, tokenizer, shard_map, shard_map_path = fixture(tmp_path)
    index = tmp_path / "train.docs.jsonl"
    index.write_text("[]\n", encoding="utf-8")
    token_manifest = tmp_path / "train.manifest.json"
    metadata = json.loads(token_manifest.read_text(encoding="utf-8"))
    metadata["document_index_sha256"] = sha(index)
    token_manifest.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(TypeError, match="document index line 1 must be an object"):
        build_category_mixture_manifest(
            mixture_config=config,
            source_register=register,
            source_register_path=register_path,
            tokenizer_path=tokenizer,
            shard_map=shard_map,
            shard_map_path=shard_map_path,
            split="train",
        )


def test_nonfinite_weight_is_rejected(tmp_path: Path) -> None:
    config, register, register_path, tokenizer, shard_map, shard_map_path = fixture(tmp_path)
    config["categories"][0]["weight"] = math.nan

    with pytest.raises(ValueError, match="weight must be finite and positive"):
        build_category_mixture_manifest(
            mixture_config=config,
            source_register=register,
            source_register_path=register_path,
            tokenizer_path=tokenizer,
            shard_map=shard_map,
            shard_map_path=shard_map_path,
            split="train",
        )


def test_token_file_tampering_is_rejected(tmp_path: Path) -> None:
    config, register, register_path, tokenizer, shard_map, shard_map_path = fixture(tmp_path)
    (tmp_path / "train.bin").write_bytes(b"tampered")

    with pytest.raises(ValueError, match="token file SHA-256 mismatch"):
        build_category_mixture_manifest(
            mixture_config=config,
            source_register=register,
            source_register_path=register_path,
            tokenizer_path=tokenizer,
            shard_map=shard_map,
            shard_map_path=shard_map_path,
            split="train",
        )
