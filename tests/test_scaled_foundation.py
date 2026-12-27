from __future__ import annotations

import pytest
import torch

from agi_ai.scaled_foundation import (
    M_PARAMETER_BUDGET,
    ScaledRecurrentModel,
    build_m_scale_model,
)


def test_m_tier_has_exact_instantiated_parameter_count() -> None:
    model = build_m_scale_model()
    assert model.count_parameters() == M_PARAMETER_BUDGET == 1_296_000
    assert model.parameter_manifest()["trainable_scalars"] == 1_296_000


def test_m_tier_parameter_formula_matches_manifest() -> None:
    model = build_m_scale_model()
    expected = (
        256 * model.hidden_size
        + model.recurrent_layers * 2 * model.hidden_size * model.recurrent_rank
    )
    assert expected == model.count_parameters()


def test_forward_shapes_and_finite_values() -> None:
    model = build_m_scale_model()
    ids = torch.tensor([[65, 66], [97, 98]], dtype=torch.long)
    logits, state = model(ids)
    assert logits.shape == (2, 2, 256)
    assert state.shape == (2, 720)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(state).all()


def test_backward_reaches_every_trainable_tensor() -> None:
    model = build_m_scale_model()
    ids = torch.tensor([[1, 2]], dtype=torch.long)
    logits, _ = model(ids)
    logits.square().mean().backward()
    parameters = list(model.parameters())
    assert all(parameter.grad is not None for parameter in parameters)
    assert all(torch.isfinite(parameter.grad).all() for parameter in parameters)


def test_chunked_execution_matches_full_sequence() -> None:
    model = build_m_scale_model()
    ids = torch.tensor([[10, 11, 12]], dtype=torch.long)
    full_logits, full_state = model(ids)
    first_logits, state = model(ids[:, :1])
    rest_logits, state = model(ids[:, 1:], state=state)
    assert torch.allclose(full_logits, torch.cat((first_logits, rest_logits), dim=1))
    assert torch.allclose(full_state, state)


def test_rejects_non_exact_budget_configuration() -> None:
    with pytest.raises(RuntimeError, match="parameter budget mismatch"):
        ScaledRecurrentModel(
            hidden_size=720,
            recurrent_rank=192,
            recurrent_layers=4,
            expected_parameter_budget=1_296_000,
        )


def test_can_build_unbudgeted_architecture_for_formula_audits() -> None:
    model = ScaledRecurrentModel(
        hidden_size=16,
        recurrent_rank=4,
        recurrent_layers=2,
        expected_parameter_budget=None,
    )
    assert model.count_parameters() == 256 * 16 + 2 * 2 * 16 * 4


def test_shared_manifest_and_unicode_codec() -> None:
    model = build_m_scale_model()
    info = model.parameter_manifest()
    assert info["trainable_scalars"] == info["total_trainable_scalars"]
    assert sum(row["numel"] for row in info["parameters"]) == M_PARAMETER_BUDGET
    assert model.decode(model.encode("中文  Δ\n")) == "中文  Δ\n"
