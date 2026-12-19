from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from agi_ai.foundation_memory import (
    MEMORY_HIDDEN_SIZE,
    MEMORY_KEY_SIZE,
    MEMORY_PARAMETER_BUDGET,
    MEMORY_VOCAB_SIZE,
    FoundationMemoryModel,
)


def test_memory_candidate_has_exact_parameter_budget() -> None:
    model = FoundationMemoryModel()
    assert model.count_parameters() == 129_600 == MEMORY_PARAMETER_BUDGET
    assert sorted(p.numel() for p in model.parameters()) == sorted([
        MEMORY_VOCAB_SIZE * MEMORY_HIDDEN_SIZE,
        MEMORY_HIDDEN_SIZE * MEMORY_HIDDEN_SIZE,
        MEMORY_KEY_SIZE * MEMORY_HIDDEN_SIZE,
        MEMORY_KEY_SIZE * MEMORY_HIDDEN_SIZE,
    ])


def test_memory_forward_and_capacity() -> None:
    model = FoundationMemoryModel(memory_capacity=3)
    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    logits, state, memory = model(ids)
    assert logits.shape == (1, 5, MEMORY_VOCAB_SIZE)
    assert state.shape == (1, MEMORY_HIDDEN_SIZE)
    assert memory.shape == (1, 3, MEMORY_HIDDEN_SIZE)
    assert torch.isfinite(logits).all()


def test_memory_candidate_gradients_reach_every_tensor() -> None:
    model = FoundationMemoryModel()
    ids = torch.tensor([[8, 9, 10, 11]], dtype=torch.long)
    logits, _, _ = model(ids)
    logits.square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_chunked_execution_preserves_state_and_memory() -> None:
    model = FoundationMemoryModel(memory_capacity=8)
    ids = torch.tensor([[31, 32, 33, 34]], dtype=torch.long)
    full_logits, full_state, full_memory = model(ids)
    first_logits, state, memory = model(ids[:, :2])
    second_logits, state, memory = model(ids[:, 2:], state=state, memory=memory)
    assert torch.allclose(full_logits, torch.cat((first_logits, second_logits), dim=1))
    assert torch.allclose(full_state, state)
    assert torch.allclose(full_memory, memory)


def test_memory_can_be_empty_and_explicit() -> None:
    model = FoundationMemoryModel()
    ids = torch.tensor([[42]], dtype=torch.long)
    logits, _, memory = model(ids)
    assert logits.shape == (1, 1, MEMORY_VOCAB_SIZE)
    assert memory.shape == (1, 1, MEMORY_HIDDEN_SIZE)


def test_memory_shape_is_validated() -> None:
    model = FoundationMemoryModel(memory_capacity=2)
    ids = torch.tensor([[1]], dtype=torch.long)
    invalid = torch.zeros((1, 3, MEMORY_HIDDEN_SIZE))
    with pytest.raises(ValueError):
        model(ids, memory=invalid)


def test_default_memory_capacity_covers_retrieval_prompt_window() -> None:
    model = FoundationMemoryModel()
    assert model.memory_capacity == 256



def test_memory_read_modes_preserve_exact_parameter_budget() -> None:
    for mode in ("learned", "disabled", "shuffled_values"):
        model = FoundationMemoryModel(memory_capacity=4, memory_read_mode=mode)
        assert model.count_parameters() == MEMORY_PARAMETER_BUDGET


def test_disabled_memory_read_returns_zero() -> None:
    model = FoundationMemoryModel(memory_read_mode="disabled")
    state = torch.randn(2, MEMORY_HIDDEN_SIZE)
    memory = torch.randn(2, 3, MEMORY_HIDDEN_SIZE)
    assert torch.equal(model._read_memory(state, memory), torch.zeros_like(state))


def test_shuffled_values_break_key_value_alignment() -> None:
    torch.manual_seed(7)
    learned = FoundationMemoryModel(memory_capacity=4, memory_read_mode="learned")
    shuffled = FoundationMemoryModel(memory_capacity=4, memory_read_mode="shuffled_values")
    shuffled.load_state_dict(learned.state_dict())
    state = torch.randn(2, MEMORY_HIDDEN_SIZE)
    memory = torch.randn(2, 4, MEMORY_HIDDEN_SIZE)
    expected = learned._read_memory(state, memory)
    actual = shuffled._read_memory(state, memory)
    assert not torch.allclose(expected, actual)


def test_memory_read_mode_is_validated() -> None:
    with pytest.raises(ValueError):
        FoundationMemoryModel(memory_read_mode="randomized")
