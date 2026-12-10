"""Tests for deterministic bilingual corpus stratification."""

import json

from scripts.stratify_bilingual_corpus import (
    build_disagreement_audit_entry,
    classify_record_language,
)


def test_source_metadata_disagreement_is_explicitly_auditable() -> None:
    record = {
        "id": "wiki-zh-1",
        "title": "中文标题",
        "source_language": "zh",
        "text": "中文内容 " + ("LatinNames and English References " * 30),
    }
    language, heuristic, method = classify_record_language(record)

    assert language == "zh"
    assert heuristic == "en"
    assert method == "source-metadata"

    audit = build_disagreement_audit_entry(record, language, heuristic, method)
    assert audit["document_id"] == "wiki-zh-1"
    assert audit["source_language"] == "zh"
    assert audit["heuristic_language"] == "en"
    assert audit["review_status"] == "pending"
    assert len(audit["text_preview"]) <= 400
