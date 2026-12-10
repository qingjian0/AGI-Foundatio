from __future__ import annotations

import pytest

from scripts.run_task_experiments import aggregate, summarize


def test_summarize_single_seed_marks_interval_unavailable() -> None:
    result = summarize([0.25])
    assert result["n"] == 1
    assert result["mean"] == 0.25
    assert result["ci95_low"] == result["ci95_high"] == 0.25
    assert result["ci95_note"] == "not estimable from one seed"


def test_summarize_multiple_seeds_uses_bounded_confidence_interval() -> None:
    result = summarize([0.2, 0.4, 0.6, 0.8, 1.0])
    assert result["n"] == 5
    assert result["mean"] == pytest.approx(0.6)
    assert 0.0 <= result["ci95_low"] < 0.6
    assert 0.6 < result["ci95_high"] <= 1.0
    assert result["ci95_note"] == "Student-t"


def test_aggregate_reports_overall_and_per_task_scores() -> None:
    reports = [
        {
            "ood": {
                "exact_match": 0.5,
                "teacher_forced": {"byte_accuracy": 0.5, "per_position": {"0": {"accuracy": 0.5}}},
                "per_task": {"causal": {"accuracy": 0.25}, "memory": {"accuracy": 0.75}},
            }
        },
        {
            "ood": {
                "exact_match": 0.75,
                "teacher_forced": {"byte_accuracy": 0.75, "per_position": {"0": {"accuracy": 1.0}}},
                "per_task": {"causal": {"accuracy": 0.5}, "memory": {"accuracy": 1.0}},
            }
        },
    ]
    result = aggregate(reports, "ood")
    assert result["overall"]["mean"] == pytest.approx(0.625)
    assert result["per_task"]["causal"]["mean"] == pytest.approx(0.375)
    assert result["per_task"]["memory"]["mean"] == pytest.approx(0.875)
    assert result["teacher_forced_byte_accuracy"]["mean"] == pytest.approx(0.625)
    assert result["teacher_forced_per_position"]["0"]["mean"] == pytest.approx(0.75)


def test_summarize_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one"):
        summarize([])
