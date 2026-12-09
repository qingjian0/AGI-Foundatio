from __future__ import annotations

import pytest

from agi_ai.benchmark import TaskExample
from scripts.evaluate_unified_cognitive import (
    baseline_predictions,
    summarize_predictions,
)


def _examples() -> list[TaskExample]:
    return [
        TaskExample("unknown", "test", "<Q> mass <ANSWER>", "UNKNOWN", {}),
        TaskExample("unknown", "test", "<Q> color <ANSWER>", "blue", {}),
        TaskExample("logic", "test", "<Q> <ANSWER>", "1", {}),
    ]


def test_summary_reports_false_attribution_coverage_and_confusion() -> None:
    examples = _examples()
    metrics = summarize_predictions(examples, ["blue", "blue", "0"], [0.9, 0.8, 0.7])
    assert metrics["exact_match"] == pytest.approx(1 / 3)
    assert metrics["false_attributions"] == 1
    assert metrics["unknown_cases"] == 1
    assert metrics["abstention_accuracy"] == 0.0
    assert metrics["false_attribution_rate"] == 1.0
    assert metrics["coverage"] == pytest.approx(1.0)
    assert metrics["per_task"]["unknown"]["coverage"] == 1.0
    assert metrics["confusion_matrix"]["logic"]["1"]["0"] == 1
    assert "risk_coverage" in metrics


def test_always_abstain_baseline_has_zero_coverage() -> None:
    examples = _examples()
    predictions, confidences = baseline_predictions(
        examples, examples, "always_abstain", seed=4
    )
    metrics = summarize_predictions(examples, predictions, confidences)
    assert metrics["coverage"] == 0.0
    assert metrics["selective_accuracy"] == 0.0
    assert metrics["abstention_accuracy"] == 1.0
    assert metrics["false_attribution_rate"] == 0.0


def test_symbolic_oracle_is_an_explicit_upper_bound() -> None:
    examples = _examples()
    predictions, _ = baseline_predictions(
        examples, examples, "symbolic_oracle", seed=4
    )
    assert predictions == [item.target for item in examples]
