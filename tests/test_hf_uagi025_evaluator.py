from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.evaluate_hf_uagi025 import load_partition, normalize_answer


def _write_partition(root: Path, split: str = "test") -> None:
    rows = [{
        "example_id": "abc123",
        "task": "toy",
        "split": split,
        "prompt": "<QUERY> answer <ANSWER>",
        "target": "A B",
        "metadata": {},
    }]
    payload = (json.dumps(rows[0], sort_keys=True) + "\\n").encode()
    (root / f"{split}.jsonl").write_bytes(payload)
    manifest = {
        "generator_version": "uagi-025-dataset-v2",
        "seed": 17,
        "splits": {
            split: {
                "file": f"{split}.jsonl",
                "count": 1,
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_normalize_answer_only_changes_case_and_whitespace() -> None:
    assert normalize_answer("  A\\n B  ") == "a b"
    assert normalize_answer("A-B") != normalize_answer("AB")


def test_load_partition_checks_manifest_and_hash(tmp_path: Path) -> None:
    _write_partition(tmp_path)
    rows, manifest = load_partition(tmp_path, "test")
    assert rows[0]["example_id"] == "abc123"
    assert manifest["generator_version"] == "uagi-025-dataset-v2"


def test_load_partition_rejects_tampered_partition(tmp_path: Path) -> None:
    _write_partition(tmp_path)
    (tmp_path / "test.jsonl").write_text("{}\\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_partition(tmp_path, "test")


def test_load_partition_rejects_legacy_generator(tmp_path: Path) -> None:
    _write_partition(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["generator_version"] = "legacy"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="expected uagi-025-dataset-v2"):
        load_partition(tmp_path, "test")
