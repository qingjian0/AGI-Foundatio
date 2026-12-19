from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from scripts.audit_agi_100m_family_budgets import build_report


def test_four_family_native_100m_references_match_formula_and_meta_parameters() -> None:
    report = build_report()
    assert report["status"] == "passed"
    assert report["candidate_count"] == 4
    assert report["formula_equals_meta_instantiation"] is True
    counts = {
        row["candidate_id"]: row["meta_instantiated_parameters"]
        for row in report["results"]
    }
    assert counts == {
        "A100-TRF-001": 100_024_704,
        "A100-SSM-001": 99_999_240,
        "A100-RWKV-001": 99_999_672,
        "A100-LIN-001": 99_971_370,
    }
    assert all(row["runtime_forward_backward_tested"] is False for row in report["results"])
