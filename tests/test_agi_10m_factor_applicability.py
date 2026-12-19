from __future__ import annotations

from scripts.audit_agi_10m_factor_applicability import build_report


def test_family_factor_applicability_audit_exposes_schema_gaps() -> None:
    report = build_report()
    assert report["candidate_count"] == 1000
    assert report["family_count"] == 25
    assert report["total_existing_factor_slots"] == 9000
    assert report["ignored_generic_factor_slots"] == 2320
    assert report["ignored_generic_factor_slot_ratio"] == 0.257778
    assert report["candidates_with_at_least_one_ignored_generic_factor"] == 960
    assert report["missing_native_axis_slots"] == 4880
    assert report["families_with_candidate_level_ignored_factors"] == 24
    assert report["families_with_missing_native_axes"] == 24
    assert report["candidate_variants_compiled"] == 0
    assert report["candidate_models_instantiated"] == 0
    assert report["candidate_training_runs"] == 0
