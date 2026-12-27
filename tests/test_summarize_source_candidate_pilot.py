"""Tests for complete/partial source candidate pilot manifests."""
from __future__ import annotations

import hashlib
import json

import pytest

from scripts.summarize_source_candidate_pilot import summarize


def write_shard(root, name, records=2):
    path = root / f"{name}.jsonl"
    rows = [
        {"text": f"sample-{i}", "source_record_metadata": {"source": f"component-{i % 2}"}}
        for i in range(records)
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    metadata = {
        "dataset": f"org/{name}",
        "config": "default",
        "revision": "a" * 40,
        "records": records,
        "bytes": path.stat().st_size,
        "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "filters": {},
        "declared_license": "ODC-BY",
        "license_review_status": "pending",
    }
    path.with_suffix(".jsonl.metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )


def test_complete_source_set(tmp_path):
    expected = ("zh-a", "zh-b", "science-c")
    for name in expected:
        write_shard(tmp_path, name)
    result = summarize(tmp_path, None, expected)
    assert result["complete"] is True
    assert result["validated_shard_count"] == 3
    assert result["missing_shards"] == []
    assert result["raw_documents"] == 6


def test_partial_source_set_names_missing_shards(tmp_path):
    write_shard(tmp_path, "zh-a")
    write_shard(tmp_path, "science-c", 3)
    result = summarize(tmp_path, None, ("zh-a", "zh-b", "science-c"))
    assert result["complete"] is False
    assert result["missing_shards"] == ["zh-b"]
    assert result["present_shard_count"] == 2
    assert result["raw_documents"] == 5


def test_unexpected_shard_prevents_complete_status(tmp_path):
    write_shard(tmp_path, "zh-a")
    write_shard(tmp_path, "extra")
    result = summarize(tmp_path, None, ("zh-a",))
    assert result["unexpected_shards"] == ["extra"]
    assert result["complete"] is False


def test_empty_shard_prevents_complete_status(tmp_path):
    write_shard(tmp_path, "empty", 0)
    result = summarize(tmp_path, None, ("empty",))
    assert result["empty_shards"] == ["empty"]
    assert result["complete"] is False


def test_metadata_hash_mismatch_is_recorded_not_silently_accepted(tmp_path):
    write_shard(tmp_path, "zh-a")
    path = tmp_path / "zh-a.jsonl"
    metadata_path = path.with_suffix(".jsonl.metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["output_sha256"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    result = summarize(tmp_path, None, ("zh-a",))
    assert result["complete"] is False
    assert result["invalid_shards"][0]["shard"] == "zh-a"
    assert "SHA-256" in result["invalid_shards"][0]["error"]


def test_missing_sidecar_is_recorded_in_manifest(tmp_path):
    (tmp_path / "zh-a.jsonl").write_text('{"text":"sample"}\n', encoding="utf-8")
    result = summarize(tmp_path, None, ("zh-a",))
    assert result["complete"] is False
    assert result["invalid_shards"][0]["shard"] == "zh-a"
    assert "sidecar" in result["invalid_shards"][0]["error"]


def test_duplicate_expected_shards_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="unique"):
        summarize(tmp_path, None, ("zh-a", "zh-a"))



def test_corrupt_optional_audit_report_does_not_invalidate_complete_sources(tmp_path):
    write_shard(tmp_path, "zh-a")
    audit_path = tmp_path / "broken-human-audit-report.json"
    audit_path.write_text("{broken json", encoding="utf-8")

    result = summarize(tmp_path, audit_path, ("zh-a",))

    assert result["complete"] is True
    assert result["invalid_shards"] == []
    assert result["human_audit_report_status"] == "invalid"
    assert "JSONDecodeError" in result["human_audit_report_error"]
    assert result["human_audit_report_sha256"] is None
