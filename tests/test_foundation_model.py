from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from agi_ai.foundation import (  # noqa: E402
    HIDDEN_SIZE,
    PARAMETER_BUDGET,
    RECURRENT_RANK,
    VOCAB_SIZE,
    FoundationModel,
)


def test_exact_trainable_parameter_budget() -> None:
    model = FoundationModel()
    assert model.count_parameters() == 129_600 == PARAMETER_BUDGET
    assert sorted(p.numel() for p in model.parameters()) == sorted([
        VOCAB_SIZE * HIDDEN_SIZE,
        RECURRENT_RANK * HIDDEN_SIZE,
        HIDDEN_SIZE * RECURRENT_RANK,
    ])


def test_tied_embedding_is_the_only_input_output_table() -> None:
    model = FoundationModel()
    manifest = model.parameter_manifest()
    assert manifest["tied_input_output_embedding"] is True
    assert [row["id"] for row in manifest["parameters"]] == [
        "recurrent_down", "recurrent_up", "embedding.weight"
    ] or {row["id"] for row in manifest["parameters"]} == {
        "recurrent_down", "recurrent_up", "embedding.weight"
    }
    assert len(list(model.parameters())) == 3
    assert not hasattr(model, "output_projection")


def test_forward_shapes_and_finite_values() -> None:
    model = FoundationModel()
    token_ids = torch.tensor([[65, 66, 67], [97, 98, 99]], dtype=torch.long)
    logits, state = model(token_ids)
    assert logits.shape == (2, 3, VOCAB_SIZE)
    assert state.shape == (2, HIDDEN_SIZE)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(state).all()


def test_all_three_tensors_receive_gradients() -> None:
    model = FoundationModel()
    token_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    logits, _ = model(token_ids)
    logits.square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_streaming_state_matches_single_sequence() -> None:
    model = FoundationModel()
    ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
    whole_logits, whole_state = model(ids)
    first_logits, state = model(ids[:, :2])
    second_logits, state = model(ids[:, 2:], state=state)
    assert torch.allclose(whole_logits, torch.cat([first_logits, second_logits], dim=1))
    assert torch.allclose(whole_state, state)


def test_utf8_byte_round_trip() -> None:
    value = "原生智能 AGI"
    assert FoundationModel.decode(FoundationModel.encode(value)) == value


def test_rejects_non_byte_ids() -> None:
    model = FoundationModel()
    with pytest.raises(ValueError):
        model(torch.tensor([[256]], dtype=torch.long))
