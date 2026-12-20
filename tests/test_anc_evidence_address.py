from __future__ import annotations

import torch

from agi_ai.anc_omega import ANCOmegaModel
from scripts.train_anc_evidence_address import (
    PARAMETERS,
    candidate,
    run_seed,
    split_pairs,
)


def test_compositional_split_is_disjoint_and_covers_atoms():
    train, heldout = split_pairs()
    assert not set(train) & set(heldout)
    assert len(train) + len(heldout) == 256
    assert {e for e, _ in train} == set(range(16))
    assert {a for _, a in train} == set(range(16))


def test_trained_address_smoke_and_evidence_controls():
    report = run_seed(17, steps=8, batch_size=8)
    assert report["parameter_count"] == PARAMETERS
    assert report["train_pair_count"] > report["heldout_pair_count"]
    assert report["initial_monitor_loss"] > 0
    assert report["final_monitor_loss"] > 0
    for section in ("train_seen", "heldout_unseen_compositions", "heldout_template_shift"):
        result = report[section]
        assert 0 <= result["evidence_bank_dual_address_top1"] <= 1
        assert 0 <= result["shuffled_binding_exact"] <= 1
        assert 0 <= result["random_top1"] <= 1
        assert result["archive_storage_bytes"] > 0


def test_model_address_diagnostic_is_parameter_neutral():
    model = ANCOmegaModel(candidate(), activation_checkpoint_chunk_size=None)
    assert model.count_parameters() == PARAMETERS
    tokens = torch.tensor([[65, 66, 67, 68]], dtype=torch.long)
    logits, features = model(tokens, return_features=True)
    assert logits.shape == (1, 4, 256)
    assert features.shape == (1, 4, 16)


def test_cross_template_augmentation_smoke():
    report = run_seed(29, steps=2, batch_size=4, augment_templates=True)
    assert report["training_mode"] == "cross_template_augmentation"
    assert report["parameter_count"] == PARAMETERS
    assert report["heldout_template_shift"]["evidence_bank_dual_address_top1"] >= 0
