"""Tests for paired Top-30 F0/F1 fusion training."""
from __future__ import annotations

import torch

import pytest

from scripts.run_top30_fusion_training import _make_batch, _forward_loss, _candidate_model
from scripts.generate_architecture_candidates import generate_candidates
from scripts.top30_retrieval_dataset_v2 import build_suite


def test_training_batch_targets_and_metadata_are_aligned() -> None:
    suite = build_suite(seed=17, examples_per_fact_count=1)
    examples = [
        next(row for row in suite["train"] if row.metadata["answerable"] == "true"),
        next(row for row in suite["train"] if row.metadata["answerable"] == "false"),
    ]
    batch = _make_batch(examples, torch.device("cpu"))
    assert batch["input_ids"].shape == batch["lm_labels"].shape
    assert batch["answerable_targets"].tolist() == [1.0, 0.0]
    assert batch["slot_targets"][0].item() >= 0
    assert batch["slot_targets"][1].item() == -1
    assert torch.all(batch["lm_labels"][0, :len(examples[0].prompt.encode())] == -100)
    assert torch.all(batch["lm_labels"][1, :len(examples[1].prompt.encode())] == -100)


def test_f1_training_loss_has_finite_gradients_for_mixed_batch() -> None:
    suite = build_suite(seed=17, examples_per_fact_count=1)
    examples = [
        next(row for row in suite["train"] if row.metadata["answerable"] == "true"),
        next(row for row in suite["train"] if row.metadata["answerable"] == "false"),
    ]
    batch = _make_batch(examples, torch.device("cpu"))
    candidate = next(item for item in generate_candidates() if item["candidate_id"] == "HIE-005")
    model = _candidate_model(candidate, "F1", 17)
    losses = _forward_loss(model, batch, "F1")
    assert all(torch.isfinite(value) for value in losses.values())
    losses["loss"].backward()
    assert model.retriever.key_encoder.embedding.weight.grad is not None
    assert model.language_model.embedding.weight.grad is not None
    assert model.retriever.key_encoder.embedding.weight.grad.abs().sum().item() > 0
    assert model.language_model.embedding.weight.grad.abs().sum().item() > 0


def test_one_step_training_writes_f0_f1_and_reuses_f2_checkpoint(tmp_path) -> None:
    from scripts.run_top30_fusion_training import run_training

    result = run_training(
        seeds=(17,), steps=1, batch_size=2, examples_per_fact_count=1,
        output_dir=tmp_path,
    )
    assert result["status"] == "COMPLETED"
    seed_result = result["runs"][0]
    assert [row["variant"] for row in seed_result["candidates"]] == ["F0", "F1"]
    assert seed_result["f2_reuse"]["matches_f1_final_state"] is True
    assert seed_result["f2_reuse"]["trained_separately"] is False
    assert (tmp_path / "f0_seed17.pt").exists()
    assert (tmp_path / "f1_seed17.pt").exists()
    assert (tmp_path / "fusion-training-summary.json").exists()
