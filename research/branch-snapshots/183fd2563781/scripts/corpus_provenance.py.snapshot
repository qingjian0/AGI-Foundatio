"""Bind corpus review and release metadata to the exact JSON bytes validated."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json_document(path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """Read once so the fingerprint cannot silently describe a second file version."""
    return parse_json_document(path.read_bytes(), label=str(path))


def parse_json_document(raw: bytes, *, label: str = "JSON") -> tuple[dict[str, Any], dict[str, str]]:
    """Parse exactly the supplied raw bytes and return their fingerprints."""
    data = decode_json_object(raw, label=label)
    blob = f"blob {len(raw)}\0".encode("ascii") + raw
    return data, {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "git_blob_sha1": hashlib.sha1(blob).hexdigest(),
    }


def decode_json_object(raw: bytes, *, label: str = "JSON") -> dict[str, Any]:
    def invalid_constant(value: str):
        raise ValueError(f"non-finite JSON constant: {value}")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_json_object,
                      parse_constant=invalid_constant)
    if not isinstance(data, dict):
        raise TypeError(f"{label} must contain a JSON object")
    return data
