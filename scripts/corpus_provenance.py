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
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_json_object)
    if not isinstance(data, dict):
        raise TypeError(f"{path} must contain a JSON object")
    blob = f"blob {len(raw)}\0".encode("ascii") + raw
    return data, {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "git_blob_sha1": hashlib.sha1(blob).hexdigest(),
    }
