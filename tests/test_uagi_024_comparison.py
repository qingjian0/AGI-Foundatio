"""Tests for the UAGI-024 matched dense/sparse systems pilot."""
from __future__ import annotations

import pytest
import torch

from agi_ai.scaled_foundation import ScaledRecurrentModel
from agi_ai.sparse_expert_foundation import SparseExpertFoundation
from scripts.compare_dense_sparse import run_comparison


def test_dense_and_sparse_controls_have_exact_matched_budget() -> None:
    dense = ScaledRecurrentModel()
    sparse = SparseExpertFoundation()
    assert dense.count_parameters() == 1_296_000
    assert sparse.count_parameters() == 1_296_000


def test_dense_sparse_pilot_runs_and_reports_system_metrics() -> None:
    report = run_comparison(
        seed=7, device_name="cpu", batch_size=1, sequence_length=3,
        warmup=0, iterations=1,
    )
    assert report["same_total_parameter_budget"] == 1_296_000
    dense = report["models"]["dense"]
    sparse = report["models"]["sparse"]
    assert dense["total_trainable_parameters"] == sparse["total_trainable_parameters"]
    assert dense["tokens_per_second"] > 0
    assert sparse["tokens_per_second"] > 0
    assert len(sparse["routing_counts"]) == 8
    assert sparse["active_parameters_per_token"] == 423_360


def test_invalid_experiment_dimensions_are_rejected() -> None:
    with pytest.raises(ValueError):
        run_comparison(batch_size=0)
