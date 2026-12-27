from __future__ import annotations

from scripts.audit_architecture_candidates import audit_candidates
from scripts.generate_architecture_candidates import generate_candidates


def test_g0_audits_all_100_and_distinguishes_blueprints_from_models() -> None:
    report = audit_candidates(generate_candidates())
    assert report["candidate_count"] == 100
    assert report["catalog_integrity"] == "pass"
    assert report["catalog_schema_pass"] == 100
    assert report["implementation_spec_complete"] == 0
    assert report["implementation_spec_incomplete"] == 100
    assert report["exact_parameter_count_verified"] == 0
    assert report["g0_disposition"] == "catalog_valid_but_implementation_specs_incomplete"
