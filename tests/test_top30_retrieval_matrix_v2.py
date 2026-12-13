"""Tests for V2 calibration metrics and one-step training runner."""
from __future__ import annotations

from scripts.run_top30_retrieval_matrix_v2 import (
    _average_precision,
    _classification_metrics,
    _roc_auc,
    _select_threshold,
)


def test_auc_and_average_precision_for_perfect_ranking() -> None:
    labels = [0, 0, 1, 1]
    scores = [-2.0, -1.0, 1.0, 2.0]
    assert _roc_auc(labels, scores) == 1.0
    assert _average_precision(labels, scores) == 1.0


def test_auc_and_average_precision_handle_ties() -> None:
    assert _roc_auc([0, 1], [0.5, 0.5]) == 0.5
    assert _average_precision([0, 1], [0.5, 0.5]) == 0.5


def test_answerable_and_unknown_error_rates_are_separate() -> None:
    result = _classification_metrics([1, 1, 0, 0], [2.0, -1.0, 1.0, -2.0], 0.0)
    assert result["true_answerable"] == 1
    assert result["true_unknown"] == 1
    assert result["false_accept"] == 1
    assert result["false_unknown"] == 1
    assert result["false_accept_rate"] == 0.5
    assert result["false_unknown_rate"] == 0.5
    assert result["balanced_accuracy"] == 0.5


def test_threshold_uses_validation_balanced_accuracy() -> None:
    labels, scores = [1, 1, 0, 0], [2.0, 1.0, -1.0, -2.0]
    selected = _select_threshold(labels, scores)
    measured = _classification_metrics(labels, scores, selected["threshold"])
    assert measured["balanced_accuracy"] == 1.0
    assert selected["validation_balanced_accuracy"] == 1.0


def test_hie005_one_step_candidate_smoke() -> None:
    from scripts.run_top30_retrieval_matrix_v2 import run_candidate

    result = run_candidate(
        candidate_id="HIE-005",
        catalog="v1",
        seeds=(17,),
        steps=1,
        batch_size=4,
        examples_per_fact_count=1,
    )
    assert result["status"] == "COMPLETED"
    assert result["actual_parameter_count"] == result["compiled_parameter_count"]
    assert set(result["aggregate"]) == {
        "assignment_ood", "key_id_ood", "key_prefix_ood",
        "unseen_value_ood", "format_ood",
    }
    run = result["runs"][0]
    assert set(run["untrained_random_model_baseline"]) == {
        "assignment_ood", "key_id_ood", "key_prefix_ood",
        "unseen_value_ood", "format_ood",
    }
    assert run["threshold_selection"]["threshold_source"] == "mixed_validation_only"
    for split in result["aggregate"]:
        metrics = run["evaluation"][split]["metrics"]
        assert metrics["examples"] == 12
        assert metrics["false_accept_rate"] is not None
        assert metrics["false_unknown_rate"] is not None
