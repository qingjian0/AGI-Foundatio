from __future__ import annotations

import json
from pathlib import Path

from scripts.generate_agi_10m_family_native_registry import build_registry

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json"


def test_v2_registry_contains_1000_family_native_candidates() -> None:
    registry = build_registry()
    candidates = registry["candidates"]
    assert registry["candidate_count"] == 1000
    assert registry["family_count"] == 25
    assert registry["candidates_per_family"] == 40
    assert registry["provenance_counts"] == {
        "established": 600,
        "original": 200,
        "theoretical": 200,
    }
    assert len({row["candidate_id"] for row in candidates}) == 1000
    overrides = json.loads(
        (ROOT / "experiments/architecture-search/agi-10m-family-native-search-space-v2.json").read_text(
            encoding="utf-8"
        )
    ).get("registry_overrides", {}).get("candidates", {})
    untouched = [row for row in candidates if row["candidate_id"] not in overrides]
    assert {row["parameter_status"] for row in untouched} == {"not_compiled"}
    assert {row["implementation_status"] for row in untouched} == {"schema_generated_only"}
    assert {row["evidence_status"] for row in untouched} == {"unvalidated"}
    assert {row["training_status"] for row in candidates} == {"not_run"}
    for candidate_id, expected in overrides.items():
        actual = next(row for row in candidates if row["candidate_id"] == candidate_id)
        for key, value in expected.items():
            assert actual[key] == value


def test_each_family_uses_only_its_native_axes_and_has_40_unique_designs() -> None:
    registry = build_registry()
    specs = {row["family"]: row for row in json.loads(
        (ROOT / "experiments/architecture-search/agi-10m-family-native-search-space-v2.json").read_text(
            encoding="utf-8"
        )
    )["families"]}
    for family in specs:
        rows = [row for row in registry["candidates"] if row["family"] == family]
        assert len(rows) == 40
        allowed = {axis["name"] for axis in specs[family]["axes"]}
        assert all(set(row["factors"]) == allowed for row in rows)
        signatures = {
            json.dumps(row["factors"], sort_keys=True, separators=(",", ":"))
            for row in rows
        }
        assert len(signatures) == 40


def test_family_constraints_and_parameter_accounting_are_explicit() -> None:
    registry = build_registry()
    for row in registry["candidates"]:
        factors = row["factors"]
        if row["family"] == "mixture_of_experts":
            assert factors["top_k"] <= factors["expert_count"]
        if row["family"] == "hierarchical_memory":
            assert (
                factors["working_capacity"]
                < factors["episodic_capacity"]
                < factors["long_term_capacity"]
            )
        assert row["parameter_target"] == 10_000_000
        assert row["parameter_tolerance_pct"] == 1
        assert row["compiler_status"] != "compiled"
        assert row["evidence_status"] in {
            "unvalidated",
            "runtime_smoke_passed_no_training",
            "extended_runtime_validation_passed_no_training",
        }


def test_committed_v2_registry_is_reproducible() -> None:
    expected = build_registry()
    actual = json.loads(REGISTRY.read_text(encoding="utf-8"))
    assert actual == expected
