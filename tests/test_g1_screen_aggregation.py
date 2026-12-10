from __future__ import annotations

import copy

import pytest

from scripts.aggregate_g1_screen import aggregate_reports


def _report(candidate_id: str, *, score: float, speed: float, params: int) -> dict:
    return {
        "candidate_id": candidate_id,
        "family": "transformer",
        "factors": {"attention": "full"},
        "protocol": {
            "seed": 17, "steps": 50, "batch_size": 8, "learning_rate": 1e-3,
            "dataset_sha256": "same-dataset", "train_examples": 72, "ood_examples": 24,
        },
        "ood": {"exact_match": score, "teacher_forced": {"byte_accuracy": score}},
        "parameters": {"estimated_active_per_token": params, "total_trainable": params},
        "optimization": {
            "input_tokens_per_second": speed,
            "ood_latency_ms_per_example": 1000.0 / speed,
            "peak_process_memory_bytes": params * 100,
        },
    }


def test_aggregate_reports_validates_protocol_and_keeps_pareto_candidates() -> None:
    reports = [
        _report("A", score=0.8, speed=100.0, params=1000),
        _report("B", score=0.7, speed=90.0, params=1100),
        _report("C", score=0.6, speed=120.0, params=900),
    ]
    result = aggregate_reports(reports, expected_count=3)
    assert result["candidate_count"] == 3
    assert set(result["pareto_front_candidate_ids"]) == {"A", "C"}
    assert result["selection_policy"].find("no composite weighted score") >= 0


def test_aggregate_reports_rejects_protocol_mismatch() -> None:
    first = _report("A", score=0.5, speed=100.0, params=1000)
    second = copy.deepcopy(first)
    second["candidate_id"] = "B"
    second["protocol"]["seed"] = 29
    with pytest.raises(ValueError, match="protocol mismatch for seed"):
        aggregate_reports([first, second], expected_count=2)


def test_aggregate_reports_rejects_duplicate_candidate_ids() -> None:
    report = _report("A", score=0.5, speed=100.0, params=1000)
    with pytest.raises(ValueError, match="duplicate IDs"):
        aggregate_reports([report, copy.deepcopy(report)], expected_count=2)
