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
