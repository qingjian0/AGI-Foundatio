from __future__ import annotations

import pytest

import json
from pathlib import Path

from scripts.generate_architecture_candidates import (
    CATALOG_VERSION,
    FAMILIES,
    generate_candidates,
    validate_candidates,
)


def test_checked_in_manifest_matches_generator() -> None:
    manifest_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "architecture_search"
        / "candidates.v1.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest == generate_candidates()


def test_generator_emits_exactly_100_unique_blueprints() -> None:
    candidates = generate_candidates()
    assert len(candidates) == 100
    assert len({item["candidate_id"] for item in candidates}) == 100
    assert {item["catalog_version"] for item in candidates} == {CATALOG_VERSION}
    assert {item["lifecycle_status"] for item in candidates} == {"blueprint_only"}


def test_family_allocation_is_exact() -> None:
    candidates = generate_candidates()
    actual = {
        family: sum(item["family"] == family for item in candidates)
        for family, _, _ in FAMILIES
    }
    assert actual == {family: count for family, count, _ in FAMILIES}


def test_architecture_factor_configurations_are_unique() -> None:
    candidates = generate_candidates()
    configs = {
        (item["family"], repr(sorted(item["factors"].items())))
        for item in candidates
    }
    assert len(configs) == 100


def test_generation_is_deterministic_for_same_seed() -> None:
    assert generate_candidates(seed=17) == generate_candidates(seed=17)
    assert generate_candidates(seed=17) != generate_candidates(seed=29)


def test_generator_rejects_non_100_count() -> None:
    with pytest.raises(ValueError, match="exactly 100"):
        generate_candidates(count=99)


def test_validation_rejects_missing_retriever() -> None:
    candidates = generate_candidates()
    target = next(item for item in candidates if item["family"] == "retrieval_augmented")
    target["factors"].pop("retriever")
    with pytest.raises(ValueError, match="requires a retriever"):
        validate_candidates(candidates)
