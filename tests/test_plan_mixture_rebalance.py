from __future__ import annotations

import pytest

from scripts.plan_mixture_rebalance import allocate_integer_quotas, build_report


def test_largest_remainder_allocates_exact_integer_budget_deterministically() -> None:
    weights = {"zh-general": 0.32, "en-general": 0.18, "math-logic": 0.10}
    first = allocate_integer_quotas(weights, 101)
    second = allocate_integer_quotas(dict(reversed(list(weights.items()))), 101)
    assert first == second
    assert sum(first.values()) == 101
    assert first == {"en-general": 30, "math-logic": 17, "zh-general": 54}


def test_planner_accepts_acquisition_audit_schema_and_budget() -> None:
    audit = {
        "actual_tokens": 100,
        "categories": {
            "zh-general": {"target_weight": 0.6, "actual_tokens_with_eos": 20},
            "en-general": {"target_weight": 0.4, "actual_tokens_with_eos": 80},
        },
    }
    report = build_report(audit, training_budget=200)
    assert report["schema_version"].endswith("-v2")
    assert report["target_training_tokens"] == 200
    assert report["sum_of_category_targets"] == 200
    assert report["categories"]["zh-general"]["target_tokens"] == 120
    assert report["categories"]["en-general"]["target_tokens"] == 80
    assert report["declared_actual_matches_category_sum"] is True


def test_planner_preserves_legacy_explicit_token_targets() -> None:
    report = build_report({"categories": {
        "code": {"target_tokens": 70, "actual_tokens": 50},
        "math-logic": {"target_tokens": 30, "actual_tokens": 40},
    }})
    assert report["categories"]["code"]["additional_tokens_needed"] == 20
    assert report["categories"]["math-logic"]["tokens_above_quota"] == 10


def test_planner_rejects_missing_or_invalid_weights() -> None:
    with pytest.raises(ValueError, match="missing target_weight"):
        build_report({"categories": {
            "code": {"actual_tokens_with_eos": 1, "target_weight": 1.0},
            "math-logic": {"actual_tokens_with_eos": 1},
        }}, training_budget=10)
    with pytest.raises(TypeError, match="target_weight"):
        build_report({"categories": {
            "code": {"actual_tokens_with_eos": 1, "target_weight": True},
        }}, training_budget=10)


def test_integer_quota_allocator_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        allocate_integer_quotas({"code": 1.0}, 0)
    with pytest.raises(ValueError):
        allocate_integer_quotas({"code": 0.0}, 10)
