"""Tests for retrieval-v2 paired bootstrap aggregation."""
from __future__ import annotations

import pytest

from scripts.aggregate_top30_retrieval_matrix_v2 import (
    aggregate_reports,
    render_markdown,
)

SEEDS = (17, 29, 43)
SPLITS = (
    "assignment_ood", "key_id_ood", "key_prefix_ood",
    "unseen_value_ood", "format_ood",
)


def _report(candidate_id: str, always_correct: bool = False) -> dict:
    runs = []
    for seed in SEEDS:
        rows = []
        for fact_count in (4, 8):
            for answerable in (1, 0):
                for index in range(4):
                    target = f"P00Vv{index}" if answerable else "UNKNOWN"
                    correct = always_correct or index % 2 == 0
                    if answerable:
                        prediction = target if correct else "P01Vwrong"
                    else:
                        prediction = "UNKNOWN" if correct else "P00Vwrong"
                    rows.append({
                        "sample_id": f"{fact_count}-{answerable}-{index}",
                        "fact_count": fact_count,
                        "target_index": 0 if answerable else -1,
                        "target_position_quartile": "Q1" if answerable else "UNKNOWN",
                        "answerable": answerable,
                        "target": target,
                        "raw_prediction": prediction,
                        "raw_prediction_bytes": list(prediction.encode("utf-8")),
                        "gated_prediction": prediction,
                        "answerability_margin": 2.0 if answerable else -2.0,
                        "target_nll_nats": 0.5,
                    })
        evaluation = {
            split: {"predictions": [dict(row) for row in rows]}
            for split in SPLITS
        }
        runs.append({
            "seed": seed,
            "manifest_sha256": f"{seed:064x}",
            "protocol": {
                "steps": 2,
                "batch_size": 2,
                "learning_rate": 0.001,
                "optimizer": "AdamW",
                "gradient_clip_norm": 1.0,
                "context_length_common": 512,
                "examples_per_fact_count": 2,
                "max_new_bytes": 16,
            },
            "threshold_selection": {
                "threshold": 0.0,
                "threshold_source": "mixed_validation_only",
            },
            "evaluation": evaluation,
        })
    return {
        "schema_version": "top30-retrieval-matrix-v2",
        "status": "COMPLETED",
        "candidate_id": candidate_id,
        "family": "hierarchical_memory",
        "actual_parameter_count": 132848,
        "compiled_parameter_count": 132848,
        "steps_per_seed": 2,
        "runs": runs,
    }


def test_bootstrap_ci_is_deterministic_and_contains_seed_mean() -> None:
    reports = [_report("HIE-005"), _report("V2-021", always_correct=True)]
    result = aggregate_reports(reports, replicates=200, bootstrap_seed=99)
    repeated = aggregate_reports(reports, replicates=200, bootstrap_seed=99)
    assert result == repeated
    metric = result["candidates"]["HIE-005"]["splits"]["assignment_ood"]["metrics"]["raw_exact_match"]
    assert metric["ci95_percentile"][0] <= metric["mean_across_seeds"]
    assert metric["ci95_percentile"][1] >= metric["mean_across_seeds"]
    assert result["candidate_count"] == 2
    assert result["seed_count"] == 3


def test_paired_delta_is_positive_and_uses_reference_alignment() -> None:
    result = aggregate_reports(
        [_report("HIE-005"), _report("V2-021", always_correct=True)],
        replicates=200,
        bootstrap_seed=7,
    )
    delta = result["paired_deltas_vs_reference"]["V2-021"]["splits"]["assignment_ood"]["raw_exact_match"]
    assert delta["mean_paired_delta"] > 0.0
    assert delta["confidence_excludes_zero"]


def test_manifest_mismatch_is_rejected() -> None:
    reports = [_report("HIE-005"), _report("V2-021")]
    reports[1]["runs"][1]["manifest_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="manifest differs"):
        aggregate_reports(reports, replicates=100)


def test_prediction_pair_mismatch_is_rejected() -> None:
    reports = [_report("HIE-005"), _report("V2-021")]
    reports[1]["runs"][0]["evaluation"]["format_ood"]["predictions"][0]["target"] = "wrong"
    with pytest.raises(ValueError, match="paired target mismatch"):
        aggregate_reports(reports, replicates=100)


def test_threshold_must_be_calibrated_on_mixed_validation() -> None:
    report = _report("HIE-005")
    report["runs"][0]["threshold_selection"]["threshold_source"] = "test_tuned"
    with pytest.raises(ValueError, match="mixed validation only"):
        aggregate_reports([report], replicates=100)


def test_markdown_contains_absolute_and_paired_results() -> None:
    result = aggregate_reports(
        [_report("HIE-005"), _report("V2-021", always_correct=True)],
        replicates=100,
    )
    markdown = render_markdown(result)
    assert "95% intervals" in markdown
    assert "V2-021 vs HIE-005" in markdown
    assert "raw_exact_match" in markdown
    assert "| Byte Accuracy | AUROC | AUPRC |" in markdown
