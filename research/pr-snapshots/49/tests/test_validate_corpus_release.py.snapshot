import hashlib
from pathlib import Path

from scripts.validate_corpus_release import validate_release


def _write_split(path: Path, content: str) -> dict:
    path.write_text(content, encoding="utf-8")
    return {
        "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "records": sum(1 for line in content.splitlines() if line.strip()),
    }


def _valid_manifest(tmp_path: Path) -> dict:
    outputs = {
        name: _write_split(tmp_path / name, '{"text":"example"}\\n')
        for name in ("train.jsonl", "validation.jsonl", "test.jsonl")
    }
    return {
        "format_version": 3,
        "dataset": {"id": "fixture-corpus", "version": "v1"},
        "inputs": [{
            "source_id": "fixture-source",
            "source_url": "https://example.org/data",
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "collected_at": "2026-12-10",
            "reviewed_by": "reviewer-1",
            "license_review_status": "verified",
        }],
        "outputs": outputs,
    }


def test_valid_release_passes_all_gates(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    assert validate_release(manifest, tmp_path) == []


def test_unverified_source_and_missing_dataset_identity_fail(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    manifest["dataset"] = {"id": "fixture-corpus"}
    manifest["inputs"][0]["license_review_status"] = "unverified"
    errors = validate_release(manifest, tmp_path)
    assert any("dataset.id and dataset.version" in item for item in errors)
    assert any("license_review_status must be verified" in item for item in errors)


def test_changed_split_fails_checksum_gate(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    (tmp_path / "train.jsonl").write_text('{"text":"tampered"}\\n', encoding="utf-8")
    assert "checksum mismatch: train.jsonl" in validate_release(manifest, tmp_path)


def test_empty_split_fails_release_gate(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    manifest["outputs"]["test.jsonl"] = _write_split(tmp_path / "test.jsonl", "")
    errors = validate_release(manifest, tmp_path)
    assert "split is empty: test.jsonl" in errors
