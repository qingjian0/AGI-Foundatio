from __future__ import annotations

import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from scripts.train_agi_10m_candidate import (
    SUPPORTED_CANDIDATES,
    ByteCorpus,
    build_model,
    forward_logits,
    scheduled_learning_rate,
    training_steps,
)


def test_byte_corpus_uses_disjoint_splits_and_deterministic_sampling(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.bin"
    corpus_path.write_bytes(bytes(range(256)) * 100)

    with ByteCorpus(corpus_path) as corpus:
        train_bounds = corpus.bounds("train")
        validation_bounds = corpus.bounds("validation")
        test_bounds = corpus.bounds("test")
        assert train_bounds[1] == validation_bounds[0]
        assert validation_bounds[1] == test_bounds[0]
        assert test_bounds[1] == corpus_path.stat().st_size

        start_a = corpus.sample_start("train", 32, random.Random(17))
        start_b = corpus.sample_start("train", 32, random.Random(17))
        assert start_a == start_b
        inputs, targets = corpus.sample_batch(
            "validation", 2, 16, random.Random(29), torch.device("cpu")
        )
        assert inputs.shape == (2, 16)
        assert targets.shape == (2, 16)
        assert torch.equal(inputs[:, 1:], targets[:, :-1])


def test_training_token_budget_requires_exact_step_divisibility() -> None:
    assert training_steps(262_144, 2, 128) == 1024
    with pytest.raises(ValueError, match="must be divisible"):
        training_steps(262_145, 2, 128)


def test_learning_rate_schedule_has_warmup_and_cosine_floor() -> None:
    base = 3e-4
    assert scheduled_learning_rate(0, 100, base, 0.1) == pytest.approx(base / 10)
    assert scheduled_learning_rate(9, 100, base, 0.1) == pytest.approx(base)
    assert scheduled_learning_rate(99, 100, base, 0.1) == pytest.approx(base * 0.1)


def test_training_matrix_contains_three_reference_and_four_family_models() -> None:
    assert SUPPORTED_CANDIDATES == (
        "R10", "M10", "T10", "F10-TRF-026", "F10-SSM-001", "F10-RWKV-003", "F10-LIN-019"
    )


@pytest.mark.parametrize("candidate_id", SUPPORTED_CANDIDATES)
def test_all_candidates_use_stable_tied_embedding_initialization(candidate_id: str) -> None:
    model = build_model(candidate_id)
    embedding_std = float(model.embedding.weight.detach().std())
    assert embedding_std == pytest.approx(0.02, rel=0.08)
    assert sum(parameter.numel() for parameter in model.parameters()) == pytest.approx(
        10_000_000, rel=0.01
    )
    tokens = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    targets = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    logits = forward_logits(model, tokens)
    initial_loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
    assert torch.isfinite(initial_loss)
    assert float(initial_loss) < 8.0
    assert float(logits.abs().max()) < 8.0
    del model


def test_forward_logits_normalizes_tensor_and_tuple_model_interfaces() -> None:
    class TensorModel(nn.Module):
        def forward(self, input_ids):
            return torch.zeros(input_ids.shape[0], input_ids.shape[1], 256)

    class TupleModel(nn.Module):
        def forward(self, input_ids):
            logits = torch.ones(input_ids.shape[0], input_ids.shape[1], 256)
            return logits, torch.zeros(input_ids.shape[0], 1)

    tokens = torch.zeros((2, 8), dtype=torch.long)
    assert forward_logits(TensorModel(), tokens).shape == (2, 8, 256)
    assert torch.equal(forward_logits(TupleModel(), tokens), torch.ones(2, 8, 256))
