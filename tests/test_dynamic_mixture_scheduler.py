from __future__ import annotations

import pytest

from scripts.dynamic_mixture_scheduler import build_dynamic_mix


@pytest.fixture
def snapshot() -> dict:
    targets = {
        "zh-general": 640_000_000,
        "en-general": 360_000_000,
        "math-logic": 200_000_000,
        "code": 240_000_000,
        "science-tech": 200_000_000,
        "books-encyclopedia": 160_000_000,
        "education-tutorials": 100_000_000,
        "other-languages": 100_000_000,
    }
    actuals = {
        "zh-general": 79_813_135,
        "en-general": 108_544_337,
        "math-logic": 531_128_879,
        "code": 153_993_689,
        "science-tech": 49_143_730,
        "books-encyclopedia": 90_232_437,
        "education-tutorials": 104_882_957,
        "other-languages": 89_909_445,
    }
    return {
        "snapshot_id": "fixture-v1",
        "target_training_tokens": 2_000_000_000,
        "categories": {
            name: {"target_tokens": target, "actual_tokens": actuals[name]}
            for name, target in targets.items()
        },
    }


def test_dynamic_mix_is_normalized_and_deterministic(snapshot: dict) -> None:
    first = build_dynamic_mix(snapshot, phase="middle", progress=0.4)
    second = build_dynamic_mix(snapshot, phase="middle", progress=0.4)
    assert first == second
    assert sum(first["category_weights"].values()) == pytest.approx(1.0)
    assert sum(first["category_percentages"].values()) == pytest.approx(100.0)
    assert first["status"] == "dynamic_sampling_plan_only_not_training_approval"


def test_deficits_raise_sampling_and_overfilled_categories_fall(snapshot: dict) -> None:
    result = build_dynamic_mix(snapshot, phase="middle")
    weights = result["category_weights"]
    assert weights["zh-general"] > 0.32
    assert weights["science-tech"] > 0.10
    assert weights["math-logic"] < 0.10
    assert weights["education-tutorials"] < 0.05


def test_feedback_changes_quality_and_loss_weights(snapshot: dict) -> None:
    baseline = build_dynamic_mix(snapshot, phase="late")
    feedback = {
        "categories": {
            "zh-general": {
                "high_or_medium_quality_rate": 0.9,
                "validation_loss_ratio": 1.2,
            },
            "science-tech": {
                "high_or_medium_quality_rate": 0.4,
                "validation_loss_ratio": 0.8,
            },
        },
    }
    adjusted = build_dynamic_mix(snapshot, feedback, phase="late")
    assert adjusted["category_weights"]["zh-general"] > baseline["category_weights"]["zh-general"]
    assert (
        adjusted["category_weights"]["science-tech"]
        < baseline["category_weights"]["science-tech"]
    )
    assert adjusted["feedback_sha256"]


def test_warmup_is_closer_to_base_targets_than_middle(snapshot: dict) -> None:
    warmup = build_dynamic_mix(snapshot, phase="warmup")
    middle = build_dynamic_mix(snapshot, phase="middle")
    assert warmup["category_weights"]["zh-general"] < middle["category_weights"]["zh-general"]
    assert warmup["category_weights"]["math-logic"] > middle["category_weights"]["math-logic"]


def test_missing_feedback_is_neutral(snapshot: dict) -> None:
    no_feedback = build_dynamic_mix(snapshot, phase="middle")
    empty_feedback = build_dynamic_mix(snapshot, {}, phase="middle")
    assert no_feedback["category_weights"] == empty_feedback["category_weights"]


def test_invalid_feedback_and_budget_are_rejected(snapshot: dict) -> None:
    with pytest.raises(ValueError, match="must be <= 1"):
        build_dynamic_mix(
            snapshot,
            {"categories": {"zh-general": {"high_or_medium_quality_rate": 1.2}}},
        )
    bad = dict(snapshot)
    bad["target_training_tokens"] = 10
    with pytest.raises(ValueError, match="must sum"):
        build_dynamic_mix(bad)
    with pytest.raises(ValueError, match="progress"):
        build_dynamic_mix(snapshot, progress=1.1)


def test_invalid_loss_ratio_is_rejected(snapshot: dict) -> None:
    with pytest.raises(ValueError, match="must be > 0"):
        build_dynamic_mix(
            snapshot,
            {"categories": {"code": {"validation_loss_ratio": 0}}},
        )


def test_progress_continuously_adjusts_deficit_urgency(snapshot: dict) -> None:
    early = build_dynamic_mix(snapshot, phase="middle", progress=0.1)
    late = build_dynamic_mix(snapshot, phase="middle", progress=0.9)
    assert late["category_weights"]["zh-general"] > early["category_weights"]["zh-general"]
    assert late["category_weights"]["math-logic"] < early["category_weights"]["math-logic"]
