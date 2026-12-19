from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.export_hf_dataset import load_mapping_registry, normalize_export_record


def _mapping(**overrides):
    row = {
        "source_id": "commonpile_libretexts_math",
        "record_id": "book-1",
        "canonical_url": "https://example.invalid/book-1",
        "domain_label": "math_logic",
        "taxonomy_authority": "https://example.invalid/catalog/subject/123",
        "taxonomy_value": "Mathematics",
        "mapping_method": "human_reviewed_authoritative_mapping_v1",
        "reviewer_id": "reviewer-fixture",
        "reviewed_at": "2026-12-18T00:00:00Z",
        "mapping_version": "libretexts-map-v1",
        "evidence_note": "Fixture: authoritative subject entry matches the record.",
        "decision": "accept",
    }
    row.update(overrides)
    return row


def test_mapping_registry_loads_only_accepted_complete_rows(tmp_path: Path) -> None:
    path = tmp_path / "mappings.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in (
            _mapping(),
            _mapping(record_id="rejected-1", decision="reject"),
            _mapping(record_id="deferred-1", decision="defer"),
        )) + "\n",
        encoding="utf-8",
    )
    mappings = load_mapping_registry(path)
    assert list(mappings) == [("commonpile_libretexts_math", "book-1")]


def test_mapping_registry_rejects_incomplete_accepted_row(tmp_path: Path) -> None:
    path = tmp_path / "mappings.jsonl"
    row = _mapping()
    row.pop("taxonomy_authority")
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="taxonomy_authority"):
        load_mapping_registry(path)


def test_export_uses_exact_record_and_url_mapping_provenance() -> None:
    source = {
        "source_id": "commonpile_libretexts_math",
        "required_domain_label": "math_logic",
    }
    mapping = _mapping()
    mappings = {(mapping["source_id"], mapping["record_id"]): mapping}
    raw = {
        "id": "book-1",
        "text": "Mathematics record body.",
        "url": "https://example.invalid/book-1",
    }
    row = normalize_export_record(raw, source, mapping_registry=mappings)
    assert row is not None
    assert row["domain_label"] == "math_logic"
    assert row["domain_label_method"] == "human_reviewed_authoritative_mapping_v1"
    assert row["domain_label_provenance"]["mapping_version"] == "libretexts-map-v1"


def test_export_does_not_apply_mapping_when_canonical_url_differs() -> None:
    source = {
        "source_id": "commonpile_libretexts_math",
        "required_domain_label": "math_logic",
    }
    mapping = _mapping()
    mappings = {(mapping["source_id"], mapping["record_id"]): mapping}
    raw = {
        "id": "book-1",
        "text": "Mathematics record body.",
        "url": "https://example.invalid/changed-url",
    }
    row = normalize_export_record(raw, source, mapping_registry=mappings)
    assert row is not None
    assert "domain_label" not in row


def test_mapping_registry_rejects_duplicate_accepted_record(tmp_path: Path) -> None:
    path = tmp_path / "mappings.jsonl"
    path.write_text(
        json.dumps(_mapping()) + "\n" + json.dumps(_mapping()) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate accepted mapping"):
        load_mapping_registry(path)
