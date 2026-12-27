import hashlib
import json
from pathlib import Path

import pytest
import torch

from agi_ai.token_storage import load_token_tensor, write_int32_values


def make_manifest(path: Path, token_ids: list[int]) -> Path:
    manifest_path = path.with_suffix(".manifest.json")
    manifest = {
        "storage_format": "raw-int32-le",
        "dtype": "int32",
        "byte_order": "little",
        "tokens": len(token_ids),
        "token_file_bytes": len(token_ids) * 4,
        "token_id_min": min(token_ids),
        "token_id_max": max(token_ids),
        "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def test_raw_int32_writer_and_memory_mapped_reader_round_trip(tmp_path: Path) -> None:
    token_ids = [0, 1, 255, 16_383, 2]
    token_path = tmp_path / "train.i32"
    with token_path.open("wb") as handle:
        write_int32_values(handle, token_ids)
    manifest_path = make_manifest(token_path, token_ids)

    tokens, metadata = load_token_tensor(
        token_path,
        storage_format="raw-int32",
        manifest_path=manifest_path,
        verify_sha256=True,
    )

    assert tokens.dtype == torch.int32
    assert tokens.tolist() == token_ids
    assert metadata is not None
    assert metadata["tokens"] == len(token_ids)


def test_raw_int32_reader_rejects_size_mismatch(tmp_path: Path) -> None:
    token_path = tmp_path / "train.i32"
    with token_path.open("wb") as handle:
        write_int32_values(handle, [0, 1, 2])
    manifest_path = make_manifest(token_path, [0, 1, 2])
    token_path.write_bytes(b"\x00" * 8)

    with pytest.raises(ValueError, match="file size mismatch"):
        load_token_tensor(token_path, "raw-int32", manifest_path)


def test_raw_int32_reader_checks_hash_when_requested(tmp_path: Path) -> None:
    token_path = tmp_path / "train.i32"
    with token_path.open("wb") as handle:
        write_int32_values(handle, [0, 1, 2, 3])
    manifest_path = make_manifest(token_path, [0, 1, 2, 3])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["output_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256"):
        load_token_tensor(token_path, "raw-int32", manifest_path, verify_sha256=True)


def test_auto_format_preserves_legacy_torch_tensor(tmp_path: Path) -> None:
    token_path = tmp_path / "train.pt"
    expected = torch.tensor([0, 3, 5, 7], dtype=torch.int32)
    torch.save(expected, token_path)

    actual, metadata = load_token_tensor(token_path)

    assert torch.equal(actual, expected)
    assert metadata is None
