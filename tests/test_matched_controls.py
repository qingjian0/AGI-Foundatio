from __future__ import annotations

import pytest
import torch

from agi_ai.control_models import (
    CONTROL_PARAMETER_BUDGET,
    ParameterMatchedGRU,
    ParameterMatchedMLP,
)


@pytest.mark.parametrize("model_class", [ParameterMatchedGRU, ParameterMatchedMLP])
def test_control_models_match_exact_parameter_budget(model_class) -> None:
    model = model_class()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == CONTROL_PARAMETER_BUDGET


@pytest.mark.parametrize("model_class", [ParameterMatchedGRU, ParameterMatchedMLP])
def test_control_models_support_incremental_state_and_gradients(model_class) -> None:
    model = model_class()
    token_ids = torch.tensor([[80, 65, 124], [81, 66, 124]], dtype=torch.long)
    full_logits, _ = model(token_ids)
    first_logits, state = model(token_ids[:, :2])
    last_logits, _ = model(token_ids[:, 2:], state=state)
    assert full_logits.shape == (2, 3, 256)
    assert first_logits.shape == (2, 2, 256)
    assert torch.allclose(full_logits[:, 2:], last_logits, atol=1e-6)
    full_logits.square().mean().backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_sparse_gru_has_exactly_448_fixed_recurrent_weights() -> None:
    model = ParameterMatchedGRU()
    total = 3 * model.hidden_size * model.hidden_size
    assert model.hh_trainable_indices.numel() == total - 448
