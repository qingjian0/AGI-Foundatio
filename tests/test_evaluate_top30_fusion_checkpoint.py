"""Regression tests for paired F1/F2 checkpoint evaluation."""
from __future__ import annotations

import torch

from scripts.evaluate_top30_fusion_checkpoint import _prompt_batch, _select_threshold
from scripts.top30_retrieval_dataset_v2 import build_suite


def test_evaluation_prompt_batch_contains_prompt_bytes_only() -> None:
    suite = build_suite(seed=17, examples_per_fact_count=1)
    rows = [suite["format_ood"][0], suite["format_ood"][-1]]
    batch = _prompt_batch(rows, torch.device("cpu"))
    assert batch["input_ids"].shape[0] == 2
    for index, row in enumerate(rows):
        expected = list(row.prompt.encode("utf-8"))
        actual = batch["input_ids"][index, :len(expected)].tolist()
        assert actual == expected
        assert len(batch["fact_keys"][index]) > 0


def test_threshold_uses_validation_balanced_accuracy() -> None:
    result = _select_threshold([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1])
    assert result["validation_balanced_accuracy"] == 1.0
    assert 0.2 <= result["threshold"] <= 0.8


def test_one_step_checkpoint_evaluates_paired_f1_f2_on_format_ood(tmp_path) -> None:
    from scripts.evaluate_top30_fusion_checkpoint import evaluate_checkpoint
    from scripts.run_top30_fusion_training import run_training

    trained = run_training(
        seeds=(17,), steps=1, batch_size=2, examples_per_fact_count=1,
        output_dir=tmp_path,
    )
    checkpoint = tmp_path / "f1_seed17.pt"
    result = evaluate_checkpoint(
        checkpoint=checkpoint, seed=17, examples_per_fact_count=1,
    )
    assert result["checkpoint_state_sha256"] == trained["runs"][0]["candidates"][1]["final_state_sha256"]
    format_pair = result["f1_f2_pairing"]["format_ood"]
    assert format_pair["same_route_predictions"] is True
    assert format_pair["same_slot_predictions"] is True
    assert format_pair["same_route_probabilities"] is True
    assert "raw_exact_match" in result["variants"]["F1"]["splits"]["format_ood"]["metrics"]
    assert "localization_accuracy" in result["variants"]["F2"]["splits"]["format_ood"]["metrics"]

    for variant in ("F1", "F2"):
        split_result = result["variants"][variant]["splits"]["format_ood"]
        metrics = split_result["metrics"]
        rows = split_result["predictions"]
        answerable = [row for row in rows if row["answerable"]]
        unknown = [row for row in rows if not row["answerable"]]
        expected_gated_answerable = sum(
            row["gated_prediction"] == row["target"] for row in answerable
        ) / len(answerable)
        expected_gated_unknown = sum(
            row["gated_prediction"] == row["target"] for row in unknown
        ) / len(unknown)
        assert abs(metrics["gated_answerable_exact_match"] - expected_gated_answerable) < 1e-12
        assert abs(metrics["gated_unknown_exact_match"] - expected_gated_unknown) < 1e-12
        assert metrics["raw_unknown_exact_match"] == metrics["unknown_exact_match"]
