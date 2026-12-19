from __future__ import annotations

import csv

import pytest

from scripts.merge_human_audit_annotations import load_annotations, merge_annotations


def _sample():
    return [
        {
            "document_id": "doc-1",
            "text": "original full text",
            "primary_category": "en-general",
            "audit_sampling_weight": 4.0,
        },
        {
            "document_id": "doc-2",
            "text": "another full text",
            "primary_category": "code",
            "audit_sampling_weight": 2.0,
        },
    ]


def _write_csv(path, rows):
    fields = ["文档ID", "人工类别", "来源相关性", "人工语言", "人工质量", "审核备注"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_merge_preserves_original_text_and_sampling_weight(tmp_path):
    path = tmp_path / "annotations.csv"
    _write_csv(path, [{
        "文档ID": "doc-1",
        "人工类别": "en-general",
        "来源相关性": "relevant",
        "人工语言": "en",
        "人工质量": "high",
        "审核备注": "",
    }])
    annotations = load_annotations(path)
    merged, report = merge_annotations(_sample(), annotations)
    assert merged[0]["text"] == "original full text"
    assert merged[0]["audit_sampling_weight"] == 4.0
    assert merged[0]["audited_category"] == "en-general"
    assert merged[1]["audited_category"] is None
    assert report["fully_labeled_records"] == 1


def test_unknown_document_id_fails():
    with pytest.raises(ValueError, match="unknown document IDs"):
        merge_annotations(_sample(), {"not-in-sample": {}})


def test_invalid_label_fails():
    with pytest.raises(ValueError, match="invalid audited_category"):
        merge_annotations(_sample(), {
            "doc-1": {"audited_category": "random-label"}
        })


def test_uncertain_requires_note():
    with pytest.raises(ValueError, match="requires audit_notes"):
        merge_annotations(_sample(), {
            "doc-1": {
                "audited_category": "uncertain",
                "audited_source_relevance": "relevant",
                "audited_language": "en",
                "audited_quality": "high",
                "audit_notes": "",
            }
        })


def test_require_complete_enforces_all_rows():
    annotations = {
        "doc-1": {
            "audited_category": "en-general",
            "audited_source_relevance": "relevant",
            "audited_language": "en",
            "audited_quality": "high",
            "audit_notes": "",
        }
    }
    with pytest.raises(ValueError, match="complete audit required"):
        merge_annotations(_sample(), annotations, require_complete=True)


def test_merge_reads_full_text_review_packet_without_using_csv_text(tmp_path):
    path = tmp_path / "annotations.csv"
    fields = ["文档ID", "正文", "人工类别", "来源相关性", "人工语言", "人工质量", "审核备注"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerow(["doc-1", "文" * 225_000, "en-general", "relevant", "en", "high", ""])
    previous_limit = csv.field_size_limit(131_072)
    try:
        annotations = load_annotations(path)
        assert csv.field_size_limit() == 131_072
    finally:
        csv.field_size_limit(previous_limit)
    merged, report = merge_annotations(_sample(), annotations)
    assert merged[0]["text"] == "original full text"
    assert report["fully_labeled_records"] == 1
