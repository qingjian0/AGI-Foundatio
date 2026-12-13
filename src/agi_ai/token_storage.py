"""Disk-backed int32 token storage for large AGI-100M corpora."""
from __future__ import annotations

import array
import hashlib
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO

import torch

RAW_INT32_FORMAT = "raw-int32-le"


def write_int32_values(handle: BinaryIO, values: Iterable[int]) -> None:
    """Append little-endian signed int32 values without retaining corpus-wide IDs."""
    if array.array("i").itemsize != 4:
        raise RuntimeError("raw-int32 storage requires a 4-byte C int")
    if sys.byteorder != "little":
        raise RuntimeError("raw-int32 storage currently requires a little-endian host")
    array.array("i", values).tofile(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_token_tensor(
    path: Path,
    storage_format: str = "auto",
    manifest_path: Path | None = None,
    verify_sha256: bool = False,
) -> tuple[torch.Tensor, dict[str, object] | None]:
    """Load a normal torch tensor or memory-map a raw-int32 token file."""
    path = Path(path)
    if storage_format == "auto":
        storage_format = (
            "raw-int32" if path.suffix.lower() in {".bin", ".i32", ".int32"} else "torch"
        )
    if storage_format == "torch":
        tokens = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 1:
            raise ValueError(f"{path} must contain a 1-D torch.Tensor")
        return tokens, None
    if storage_format != "raw-int32":
        raise ValueError("storage_format must be auto, torch, or raw-int32")
    if sys.byteorder != "little":
        raise RuntimeError("raw-int32 storage currently requires a little-endian host")
    if manifest_path is None:
        raise ValueError("raw-int32 input requires --token-manifest")
    metadata = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("storage_format") != RAW_INT32_FORMAT:
        raise ValueError("token manifest does not declare raw-int32-le storage")
    if metadata.get("dtype") != "int32" or metadata.get("byte_order") != "little":
        raise ValueError("raw-int32 manifest has an unsupported dtype or byte order")

    token_count = metadata.get("tokens")
    token_bytes = metadata.get("token_file_bytes")
    minimum = metadata.get("token_id_min")
    maximum = metadata.get("token_id_max")
    if (
        isinstance(token_count, bool)
        or not isinstance(token_count, int)
        or token_count <= 0
        or isinstance(token_bytes, bool)
        or not isinstance(token_bytes, int)
        or token_bytes != token_count * 4
        or isinstance(minimum, bool)
        or not isinstance(minimum, int)
        or isinstance(maximum, bool)
        or not isinstance(maximum, int)
        or minimum < 0
        or maximum < minimum
    ):
        raise ValueError("raw-int32 manifest has invalid token count, byte size, or ID range")
    actual_bytes = path.stat().st_size
    if actual_bytes != token_bytes:
        raise ValueError(
            f"raw-int32 file size mismatch: expected {token_bytes}, found {actual_bytes}"
        )
    expected_digest = metadata.get("output_sha256")
    if not isinstance(expected_digest, str) or len(expected_digest) != 64:
        raise ValueError("raw-int32 manifest is missing output_sha256")
    if verify_sha256 and sha256_file(path) != expected_digest:
        raise ValueError("raw-int32 token file SHA-256 does not match its manifest")
    tokens = torch.from_file(
        str(path), shared=False, size=token_count, dtype=torch.int32
    )
    return tokens, metadata
