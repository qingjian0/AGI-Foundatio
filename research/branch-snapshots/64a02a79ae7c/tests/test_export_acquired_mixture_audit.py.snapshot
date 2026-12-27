from __future__ import annotations

import csv
import json

import pytest

from scripts.export_acquired_mixture_audit import export_packets


def row(doc: str, stratum: str) -> dict:
    return {
        "document_id": doc,
        "title": f"Title {doc}",
        "text": f"Text {doc}",
        "source": {
            "source_id": "example/source",
            "config": "default",
            "dataset_revision": "a" * 40,
            "source_url": "https://example.com",
        },
        "content_sha256": "b" * 64,
        "primary_category": "en-general",
        "audit_stratum": stratum,
        "audit_stratum_population": 100,
        "audit_sampling_weight": 50.0,
    }


def write_sample(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for item in rows:
            handle.write(json.dumps(item) + "\n")


def test_export_preserves_rows_and_stratifies_double_review(tmp_path):
    sample = tmp_path / "sample.jsonl"
    output = tmp_path / "packets"
    write_sample(
        sample,
        [
            row("1", "a"),
            row("2", "a"),
            row("3", "b"),
            row("4", "b"),
        ],
    )
    report = export_packets(sample, output, double_review_fraction=0.5, seed=7)

    with (output / "reviewer-a-600.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        primary = list(csv.DictReader(handle))
    with (output / "reviewer-b-double-review.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        second = list(csv.DictReader(handle))

    assert len(primary) == 4
    assert len(second) == 2
    assert {item["文档ID"] for item in second} <= {
        item["文档ID"] for item in primary
    }
    assert all(item["人工类别"] == "" and item["正文"] for item in primary)
    assert report["strata_count"] == 2
    assert report["reviewer_b_records"] == 2
    assert (output / "review-packet-manifest.json").is_file()


def test_export_double_review_is_deterministic(tmp_path):
    sample = tmp_path / "sample.jsonl"
    write_sample(sample, [row(str(index), "a") for index in range(10)])
    export_packets(sample, tmp_path / "a", seed=9)
    export_packets(sample, tmp_path / "b", seed=9)
    assert (
        tmp_path / "a/reviewer-b-double-review.csv"
    ).read_bytes() == (
        tmp_path / "b/reviewer-b-double-review.csv"
    ).read_bytes()


def test_duplicate_document_ids_fail(tmp_path):
    sample = tmp_path / "sample.jsonl"
    item = row("dup", "a")
    write_sample(sample, [item, item])
    with pytest.raises(ValueError, match="duplicate document_id"):
        export_packets(sample, tmp_path / "out")


def test_invalid_fraction_fails(tmp_path):
    sample = tmp_path / "sample.jsonl"
    write_sample(sample, [row("1", "a")])
    with pytest.raises(ValueError, match="double_review_fraction"):
        export_packets(sample, tmp_path / "out", double_review_fraction=0)


def test_export_accepts_explicit_null_default_config(tmp_path):
    sample = tmp_path / "sample.jsonl"
    item = row("1", "en-general|example/source|default-config")
    item["source"]["config"] = None
    write_sample(sample, [item])
    output = tmp_path / "packets"
    report = export_packets(sample, output)
    with (output / report["reviewer_a_csv"]).open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        primary = list(csv.DictReader(handle))
    assert primary[0]["配置"] == ""
    assert primary[0]["来源版本"] == "a" * 40
    assert primary[0]["审核分层"] == item["audit_stratum"]
    assert json.loads(sample.read_text())["source"]["config"] is None


@pytest.mark.parametrize("config", [1, "", " ", False, []])
def test_export_rejects_invalid_config(tmp_path, config):
    sample = tmp_path / "sample.jsonl"
    item = row("1", "a")
    item["source"]["config"] = config
    write_sample(sample, [item])
    with pytest.raises(ValueError, match="source.config must be null or a name"):
        export_packets(sample, tmp_path / "packets")


def test_export_rejects_missing_config(tmp_path):
    sample = tmp_path / "sample.jsonl"
    item = row("1", "a")
    del item["source"]["config"]
    write_sample(sample, [item])
    with pytest.raises(ValueError, match="source.config required"):
        export_packets(sample, tmp_path / "packets")
