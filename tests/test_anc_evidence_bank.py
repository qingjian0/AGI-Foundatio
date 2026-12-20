from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from agi_ai.anc_evidence_bank import (
    ANCEvidenceBank,
    answer_with_evidence,
    build_anc_evidence_bank,
)
from agi_ai.anc_omega import ANCOmegaModel
from scripts import train_agi_100m_linear_attention as trainer

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/architecture-search/agi-100m-anc-omega-reference-v1.json"


def tiny_candidate(tmp_path):
    manifest, _ = trainer.load_model_candidate(MANIFEST)
    manifest["architecture"].update(
        hidden_width=16, group_dim=4, feed_forward_width=32,
        layer_count=2, context_length=64,
    )
    manifest["target_trainable_parameters"] = 7_552
    manifest["parameter_accounting"]["formula_trainable_parameters"] = 7_552
    path = tmp_path / "anc-evidence-tiny.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return trainer.load_model_candidate(path)[1]


def test_evidence_bank_defaults_to_semantic_address_and_allows_dynamic_ablation():
    bank = ANCEvidenceBank()
    assert bank.semantic_weight == 1.0
    assert bank.dynamic_weight == 0.0
    mixed = ANCEvidenceBank(semantic_weight=0.95, dynamic_weight=0.05)
    assert mixed.semantic_weight == pytest.approx(0.95)
    assert mixed.dynamic_weight == pytest.approx(0.05)


def test_feature_return_preserves_logits_and_parameter_count(tmp_path):
    model = ANCOmegaModel(tiny_candidate(tmp_path), activation_checkpoint_chunk_size=4).eval()
    tokens = torch.randint(0, 256, (1, 13))
    with torch.inference_mode():
        expected = model(tokens)
        logits, state, features = model(tokens, return_state=True, return_features=True)
        logits_only, feature_only = model(tokens, return_features=True)
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(logits_only, expected)
    assert features.shape == (1, 13, 16)
    assert feature_only.shape == features.shape
    assert model.count_parameters() == 7_552
    assert len(state.fast_memory) == 2 and len(state.slow_memory) == 2


def test_native_address_lookup_and_binding_shuffle():
    bank = ANCEvidenceBank(capacity=8, max_note_tokens=8)
    keys = [
        torch.tensor([1.0, 0.0, 0.0, 0.0]),
        torch.tensor([0.0, 1.0, 0.0, 0.0]),
        torch.tensor([0.0, 0.0, 1.0, 0.0]),
    ]
    values = [b"red", b"blue", b"green"]
    for position, (key, value) in enumerate(zip(keys, values, strict=True)):
        bank.write(
            torch.tensor(list(value), dtype=torch.long),
            key, key, torch.zeros_like(key), position=position * 10,
        )
    query = keys[1] + torch.tensor([0.02, 0.0, 0.0, 0.0])
    hits = bank.retrieve(query, keys[1], torch.zeros_like(query), top_k=1)
    assert hits[0].position == 10
    assert bank.replay_tokens(hits, separator_byte=None).tolist() == list(b"blue")

    shuffled = ANCEvidenceBank(capacity=8, max_note_tokens=8)
    for position, (key, value) in enumerate(zip(keys, [b"green", b"red", b"blue"], strict=True)):
        shuffled.write(
            torch.tensor(list(value), dtype=torch.long),
            key, key, torch.zeros_like(key), position=position * 10,
        )
    shuffled_hit = shuffled.retrieve(query, keys[1], torch.zeros_like(query), top_k=1)
    assert shuffled.replay_tokens(shuffled_hit, separator_byte=None).tolist() == list(b"red")
    assert shuffled_hit[0].note_id == hits[0].note_id


def test_residual_gated_diversity_eviction_and_duplicate_suppression():
    bank = ANCEvidenceBank(capacity=2, max_note_tokens=4)
    vectors = [
        torch.tensor([1.0, 0.0, 0.0, 0.0]),
        torch.tensor([0.0, 1.0, 0.0, 0.0]),
        torch.tensor([0.0, 0.0, 1.0, 0.0]),
    ]
    assert bank.write(torch.tensor([65]), vectors[0], vectors[0], torch.zeros(4), position=0)
    assert not bank.write(torch.tensor([65]), vectors[0], vectors[0], torch.zeros(4), position=1)
    assert bank.write(torch.tensor([66]), vectors[1], vectors[1], torch.zeros(4), position=2)
    assert bank.write(torch.tensor([67]), vectors[2], vectors[2] * 3, torch.zeros(4), position=3)
    assert len(bank) == 2
    hits = bank.retrieve(vectors[2], vectors[2] * 3, torch.zeros(4), top_k=2)
    assert hits[0].position == 3


def test_replay_order_and_archive_roundtrip():
    bank = ANCEvidenceBank(capacity=4, max_note_tokens=8)
    pairs = [
        (torch.tensor([66]), torch.tensor([0.0, 1.0]), 20),
        (torch.tensor([65]), torch.tensor([1.0, 0.0]), 0),
    ]
    for tokens, feature, position in pairs:
        bank.write(tokens, feature, feature, torch.zeros_like(feature), position=position)
    hits = bank.retrieve(
        torch.tensor([0.7, 0.7]), torch.tensor([0.7, 0.7]), torch.zeros(2), top_k=2,
    )
    assert bank.replay_tokens(hits).tolist() == [65, 10, 66]
    restored = ANCEvidenceBank.from_dict(bank.to_dict())
    assert restored.to_dict() == bank.to_dict()
    assert restored.estimated_storage_bytes == bank.estimated_storage_bytes


def test_model_context_write_and_query_replay(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(73)
    model = ANCOmegaModel(tiny_candidate(tmp_path), activation_checkpoint_chunk_size=4).eval()
    context = torch.tensor(
        [list(b"alpha is seven\nbeta is nine\ngamma is five")], dtype=torch.long,
    )
    bank, context_state = build_anc_evidence_bank(
        model, context, note_length=12, capacity=4,
    )
    assert len(bank) >= 2
    assert context_state.layers[-1].shape == (1, 4, 4)
    query = torch.tensor([list(b"what is alpha?")], dtype=torch.long)
    base_state = model.initial_state(1)
    before_state = tuple(layer.clone() for layer in base_state.layers)
    answer = answer_with_evidence(model, bank, query, base_state=base_state, top_k=2)
    assert answer.logits.shape == (1, query.shape[1], 256)
    assert torch.isfinite(answer.logits).all()
    assert answer.replay_tokens.numel() > 0
    assert len(answer.hits) <= 2
    assert answer.state.layers[-1].shape == (1, 4, 4)
    direct = model(torch.cat((answer.replay_tokens, query[0])).unsqueeze(0), base_state)
    torch.testing.assert_close(
        answer.logits, direct[:, answer.replay_tokens.numel():], rtol=0, atol=0,
    )
    for before, after in zip(before_state, base_state.layers, strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_empty_archive_replays_query_only():
    bank = ANCEvidenceBank()
    assert bank.retrieve(torch.ones(4), torch.ones(4), torch.zeros(4)) == ()
    assert bank.replay_tokens(()).numel() == 0


def test_invalid_archive_contracts():
    with pytest.raises(ValueError):
        ANCEvidenceBank(capacity=0)
    bank = ANCEvidenceBank()
    with pytest.raises(ValueError):
        bank.write(torch.tensor([256]), torch.ones(4), torch.ones(4), torch.zeros(4), position=0)
    with pytest.raises(ValueError):
        ANCEvidenceBank.from_dict({"schema_version": "wrong"})
