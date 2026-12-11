"""Tests for bounded corpus acquisition metadata."""

from scripts.collect_hf_corpus import build_record


def test_collector_preserves_declared_license_without_approving_source() -> None:
    record = build_record(
        {"id": "doc-1", "url": "https://example.org/doc", "title": "Example"},
        "Document body",
        dataset="example/dataset",
        revision="abc123",
        config=None,
        split="train",
        language_filter="all",
        language_field=None,
        source_language="en",
        declared_license="ODC-BY",
        collected_at="2026-12-10T00:00:00+00:00",
    )

    assert record["source"]["declared_license"] == "ODC-BY"
    assert record["source"]["license_review_status"] == "pending"
    assert record["text"] == "Document body"
    assert record["source_record_id"] == "doc-1"
    assert record["content_sha256"] == __import__("hashlib").sha256(
        b"Document body"
    ).hexdigest()
