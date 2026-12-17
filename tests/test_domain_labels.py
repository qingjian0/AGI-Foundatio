from __future__ import annotations

from scripts.domain_labels import classify_domain_from_metadata


def test_arxiv_math_taxonomy_is_labeled_with_provenance() -> None:
    result = classify_domain_from_metadata({"categories": ["math.NT", "math.AG"]})
    assert result is not None
    assert result["domain_label"] == "math_logic"
    assert result["domain_label_method"] == "explicit_taxonomy_metadata_v1"
    assert result["domain_label_confidence"] == 1.0
    assert len(result["domain_label_evidence"]) == 2


def test_science_taxonomy_is_labeled() -> None:
    result = classify_domain_from_metadata({"primary_category": "physics.optics"})
    assert result is not None
    assert result["domain_label"] == "science_technology"


def test_ambiguous_or_unrecognized_metadata_is_not_guessed() -> None:
    assert classify_domain_from_metadata({"categories": ["math.NT", "physics.optics"]}) is None
    assert classify_domain_from_metadata({"title": "A study of mathematical physics"}) is None
    assert classify_domain_from_metadata({"category": "miscellaneous"}) is None


def test_explicit_domain_label_is_supported_as_taxonomy_value() -> None:
    result = classify_domain_from_metadata({"domain_label": "science_technology"})
    assert result is not None
    assert result["domain_label"] == "science_technology"

from scripts.export_hf_dataset import normalize_export_record


def test_exporter_attaches_metadata_label_and_audit_provenance() -> None:
    source = {
        "source_id": "fixture_math",
        "dataset_license": "cc0-1.0",
        "required_domain_label": "math_logic",
    }
    row = normalize_export_record(
        {"id": "paper-1", "text": "A mathematical paper.", "metadata": {"categories": ["math.NT"]}},
        source,
    )
    assert row is not None
    assert row["domain_label"] == "math_logic"
    assert row["domain_label_method"] == "explicit_taxonomy_metadata_v1"
    assert row["domain_label_confidence"] == 1.0
    assert row["domain_label_evidence"] == [{"field": "categories", "value": "math.NT"}]


def test_exporter_leaves_unclassifiable_record_unlabeled() -> None:
    source = {
        "source_id": "fixture_math",
        "dataset_license": "cc0-1.0",
        "required_domain_label": "math_logic",
    }
    row = normalize_export_record(
        {"id": "paper-2", "text": "A paper.", "metadata": {"title": "Miscellaneous"}},
        source,
    )
    assert row is not None
    assert "domain_label" not in row

def test_exporter_reads_top_level_taxonomy_fields() -> None:
    source = {
        "source_id": "fixture_math",
        "dataset_license": "cc0-1.0",
        "required_domain_label": "math_logic",
    }
    row = normalize_export_record(
        {"id": "paper-3", "text": "A paper.", "categories": ["math.NT"]},
        source,
    )
    assert row is not None
    assert row["domain_label"] == "math_logic"
    assert row["domain_label_evidence"] == [{"field": "categories", "value": "math.NT"}]


def test_exporter_consumes_arxiv_enrichment_metadata_with_provenance() -> None:
    source = {
        "source_id": "fixture_arxiv",
        "dataset_license": "cc0-1.0",
        "required_domain_label": "math_logic",
    }
    row = normalize_export_record(
        {
            "id": "2301.01234",
            "text": "An arXiv abstract.",
            "arxiv_metadata": {
                "arxiv_id": "2301.01234",
                "primary_category": "math.NT",
                "categories": ["math.NT", "math.AG"],
            },
            "arxiv_metadata_provenance": {
                "provider": "arXiv Atom API",
                "mapping_version": "arxiv-category-map-v1",
            },
        },
        source,
    )
    assert row is not None
    assert row["domain_label"] == "math_logic"
    assert row["domain_label_method"] == "explicit_taxonomy_metadata_v1"
    assert row["domain_label_provenance"]["provider"] == "arXiv Atom API"
