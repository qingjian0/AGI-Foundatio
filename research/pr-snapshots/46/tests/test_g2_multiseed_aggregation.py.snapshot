from __future__ import annotations

import copy

import pytest

from scripts.aggregate_g2_multiseed import aggregate_reports


def _report(candidate_id: str, seed: int, *, score: float, accuracy: float) -> dict:
    return {
        "candidate_id": candidate_id,
        "family": "episodic_memory",
        "factors": {"memory": "ring"},
        "seed": seed,
        "protocol": {
            "task": "symbol_copy_composition",
            "steps": 1000,
            "batch_size": 8,
            "train_examples": 72,
            "ood_examples": 24,
            "learning_rate": 1e-3,
            "max_new_bytes": 6,
            "optimizer": "AdamW",
            "gradient_clip_norm": 1.0,
            "dataset_sha256": f"dataset-{seed}",
        },
        "parameters": {"total_trainable": 133000, "estimated_active_per_token": 133000},
        "train": {"exact_match": 0.8, "teacher_forced": {"byte_accuracy": 0.9}},
        "ood": {
            "exact_match": score,
            "teacher_forced": {"byte_accuracy": accuracy},
            "mean_target_loss_nats": 1.2,
        },
        "optimization": {
            "final_train_loss_nats_per_target_byte": 0.5,
            "input_tokens_per_second": 10000,
            "ood_latency_ms_per_example": 2.0,
            "peak_process_memory_bytes": 400000000,
        },
        "runtime": {"mean_observed_dynamic_depth": None},
        "compute": {"profiled_forward_operator_flops_per_probe_input_token": 100000},
    }


def test_aggregate_reports_uses_all_three_seeds_and_ranks_by_mean_ood() -> None:
    reports = []
    for seed in (17, 29, 43):
        reports.append(_report("A", seed, score=1 / 24, accuracy=0.4))
        reports.append(_report("B", seed, score=0.0, accuracy=0.5))
    result = aggregate_reports(reports, ["A", "B"])
    assert result["report_count"] == 6
    assert result["seed_count"] == 3
    assert result["top12_candidate_ids"][0] == "A"
    assert result["candidates"][0]["metrics"]["ood_exact_match_mean"] == pytest.approx(1 / 24)
    assert result["candidates"][0]["metrics"]["ood_exact_match_stats"]["stddev"] == 0


def test_aggregate_reports_rejects_missing_candidate_seed_pair() -> None:
    reports = [
        _report(candidate_id, seed, score=0.0, accuracy=0.1)
        for candidate_id in ("A", "B")
        for seed in (17, 29, 43)
    ]
    with pytest.raises(ValueError, match="G2 report matrix mismatch"):
        aggregate_reports(reports[:-1], ["A", "B"])


def test_aggregate_reports_rejects_seed_protocol_mismatch() -> None:
    reports = [
        _report(candidate_id, seed, score=0.0, accuracy=0.1)
        for candidate_id in ("A", "B")
        for seed in (17, 29, 43)
    ]
    changed = copy.deepcopy(reports[-1])
    changed["protocol"]["steps"] = 999
    reports[-1] = changed
    with pytest.raises(ValueError, match="G2 protocol mismatch"):
        aggregate_reports(reports, ["A", "B"])
