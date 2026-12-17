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
