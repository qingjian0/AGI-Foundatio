from __future__ import annotations

from scripts.audit_agi_10m_factor_grid import build_report


def test_agi_10m_family_counts_are_balanced_but_factor_grid_is_not_matched() -> None:
    report = build_report()
    assert report["candidate_count"] == 1000
    assert report["family_count"] == 25
    assert report["unique_candidate_ids"] == 1000
    assert report["unique_family_plus_factor_signatures"] == 1000
    assert report["unique_factor_vectors_across_all_families"] == 1000
    assert set(report["family_candidate_counts"].values()) == {40}
    assert set(report["unique_factor_vectors_per_family"].values()) == {40}
    assert report["factor_vector_family_coverage_distribution"] == {"1": 1000}
    assert report["factor_vectors_shared_by_multiple_families"] == 0
    assert report["balanced_family_allocation"] is True
    assert report["matched_cross_family_factor_grid"] is False
    assert report["candidate_specific_graphs_compiled"] == 0
    assert report["candidate_models_instantiated"] == 0
