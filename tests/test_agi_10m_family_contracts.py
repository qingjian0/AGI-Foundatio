from __future__ import annotations

from scripts.audit_agi_10m_family_contracts import build_report


def test_all_25_families_have_explicit_native_mechanism_contracts() -> None:
    report = build_report()
    assert report["candidate_count"] == 1000
    assert report["family_count"] == 25
    assert sum(report["family_candidate_counts"].values()) == 1000
    assert report["registry_provenance_counts"] == {
        "established": 600,
        "original": 200,
        "theoretical": 200,
    }
    assert report["family_readiness_counts"] == {
        "family_native_compiler_runtime_validated": 1,
        "exact_10m_reference_prototype": 3,
        "legacy_module_available_requires_10m_adapter": 5,
        "native_module_required": 6,
        "original_hypothesis_specification_required": 5,
        "theory_specification_required": 5,
    }
    assert report["candidate_readiness_counts"] == {
        "family_native_compiler_runtime_validated": 40,
        "exact_10m_reference_prototype": 120,
        "legacy_module_available_requires_10m_adapter": 200,
        "native_module_required": 240,
        "original_hypothesis_specification_required": 200,
        "theory_specification_required": 200,
    }
    assert report["candidate_variants_compiled"] == 4
    assert report["candidate_models_instantiated"] == 4
    assert report["candidate_variants_runtime_validated"] == 4
    assert report["candidate_training_runs"] == 0
