from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_agi_10m_factor_grid import build_report


def test_agi_10m_factor_grid_is_balanced_across_25_families() -> None:
    report = build_report()
    assert report["candidate_count"] == 1000
    assert report["family_count"] == 25
    assert report["unique_candidate_ids"] == 1000
    assert report["unique_family_plus_factor_signatures"] == 1000
    assert report["unique_factor_templates_across_families"] == 40
    assert report["balanced_cross_family_factor_grid"] is True
    assert set(report["families_with_template_counts"].values()) == {40}
    assert report["families_per_factor_template_distribution"] == {"25": 40}
    assert report["candidate_specific_graphs_compiled"] == 0
    assert report["candidate_models_instantiated"] == 0
