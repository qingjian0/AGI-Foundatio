"""Regression tests for the Top-30 executable implementation census."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.run_top30_implementation_census import REGISTRY, run_census

ROOT = Path(__file__).resolve().parents[1]


def test_top30_implementation_census_instantiates_all_candidates() -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    result = run_census(registry, smoke_length=8)
    assert result["status"] == "PASS"
    assert result["candidate_count"] == 30
    assert result["instantiated_count"] == 30
    assert result["forward_smoke_pass_count"] == 30
    assert len({row["candidate_id"] for row in result["candidates"]}) == 30
    assert all(row["actual_trainable_parameters"] > 0 for row in result["candidates"])
    assert all(row["forward_shape"] == [1, 8, 256] for row in result["candidates"])


def test_parameter_formula_differences_are_explicit() -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    result = run_census(registry, smoke_length=4)
    assert result["parameter_formula_exact_count"] + result["parameter_formula_mismatch_count"] == 30
    assert len(result["parameter_formula_mismatches"]) == result["parameter_formula_mismatch_count"]
