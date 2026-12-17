from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from agi_ai.scale10m import EpisodicMemory10M, Recurrent10M, TARGET_PARAMETERS


def _assert_finite_gradients(model) -> None:
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert trainable
    assert all(parameter.grad is not None for parameter in trainable)
    assert all(torch.isfinite(parameter.grad).all() for parameter in trainable)


def test_recurrent_10m_exact_parameter_count_and_manifest() -> None:
    model = Recurrent10M()
    manifest = model.parameter_manifest()
    assert model.count_parameters() == TARGET_PARAMETERS == 10_000_000
    assert manifest["trainable_parameters"] == TARGET_PARAMETERS
    assert manifest["tied_input_output_embedding"] is True
    assert sum(row["numel"] for row in manifest["parameters"]) == TARGET_PARAMETERS


def test_recurrent_10m_forward_backward() -> None:
    model = Recurrent10M()
    ids = torch.tensor([[65, 66]], dtype=torch.long)
    logits, state = model(ids)
    assert logits.shape == (1, 2, 256)
    assert state.shape == (1, 2500)
    assert torch.isfinite(logits).all()
    logits.float().square().mean().backward()
    _assert_finite_gradients(model)


def test_memory_10m_exact_parameter_count_and_manifest() -> None:
    model = EpisodicMemory10M(memory_capacity=4)
    manifest = model.parameter_manifest()
    assert model.count_parameters() == TARGET_PARAMETERS == 10_000_000
    assert manifest["runtime_memory_is_trainable_parameter"] is False
    assert manifest["runtime_memory_capacity"] == 4
    assert sum(row["numel"] for row in manifest["parameters"]) == TARGET_PARAMETERS


def test_memory_10m_forward_backward_and_capacity() -> None:
    model = EpisodicMemory10M(memory_capacity=2)
    ids = torch.tensor([[11, 12, 13]], dtype=torch.long)
    logits, state, memory = model(ids)
    assert logits.shape == (1, 3, 256)
    assert state.shape == (1, 2500)
    assert memory.shape == (1, 2, 2500)
    assert torch.isfinite(logits).all()
    logits.float().square().mean().backward()
    _assert_finite_gradients(model)


def test_memory_10m_chunked_streaming_matches_full_sequence() -> None:
    model = EpisodicMemory10M(memory_capacity=8).eval()
    ids = torch.tensor([[21, 22, 23]], dtype=torch.long)
    with torch.no_grad():
        full_logits, full_state, full_memory = model(ids)
        first_logits, state, memory = model(ids[:, :1])
        second_logits, state, memory = model(ids[:, 1:], state=state, memory=memory)
    assert torch.allclose(full_logits, torch.cat((first_logits, second_logits), dim=1))
    assert torch.allclose(full_state, state)
    assert torch.allclose(full_memory, memory)
