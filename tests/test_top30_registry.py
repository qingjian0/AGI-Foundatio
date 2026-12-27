"""Tests for the checked-in Top-30 architecture registry."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from scripts.validate_top30_registry import validate_registry

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "experiments/architecture-search/top30-unified-registry-v1.json"


@pytest.fixture
def registry() -> dict:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def test_checked_in_top30_registry_passes(registry: dict) -> None:
    result = validate_registry(registry)
    assert result["status"] == "PASS"
    assert result["candidate_count"] == 30
    assert result["family_counts"] == {
        "episodic_memory": 16,
        "hierarchical_memory": 11,
        "transformer": 3,
    }


def test_duplicate_candidate_id_is_rejected(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    broken["candidates"][1]["candidate_id"] = broken["candidates"][0]["candidate_id"]
    with pytest.raises(ValueError, match="candidate_id values must be unique"):
        validate_registry(broken)


def test_nonconsecutive_rank_is_rejected(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    broken["candidates"][1]["rank"] = 4
    with pytest.raises(ValueError, match="rank sequence mismatch"):
        validate_registry(broken)


def test_out_of_range_metric_is_rejected(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    broken["candidates"][0]["g3_v1_1"]["grid_planning_ood_em_pct"] = 101
    with pytest.raises(ValueError, match="outside"):
        validate_registry(broken)


def test_family_count_mismatch_is_rejected(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    broken["candidates"][0]["family"] = "state_space"
    with pytest.raises(ValueError, match="family counts mismatch"):
        validate_registry(broken)


def test_delayed_retrieval_failure_is_preserved(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    broken["candidates"][0]["g3_v1_1"]["delayed_retrieval_ood_em_pct"] = 0.01
    with pytest.raises(ValueError, match="delayed-retrieval OOD EM"):
        validate_registry(broken)
