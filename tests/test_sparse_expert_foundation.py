from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from agi_ai.sparse_expert_foundation import (
    PARAMETER_BUDGET,
    SparseExpertFoundation,
    build_sparse_expert_model,
)


def test_sparse_expert_model_has_exact_total_parameter_count() -> None:
    model = build_sparse_expert_model()
    manifest = model.parameter_manifest()
    assert model.count_parameters() == PARAMETER_BUDGET == 1_296_000
    assert manifest["total_trainable_scalars"] == PARAMETER_BUDGET


def test_parameter_formula_and_active_parameter_count() -> None:
    model = build_sparse_expert_model()
    expected_total = (
        256 * model.hidden_size
        + 2 * model.hidden_size * model.shared_rank
        + model.hidden_size * model.expert_count
        + model.expert_count * 2 * model.hidden_size * model.expert_rank
    )
    assert expected_total == model.count_parameters()
    assert model.active_parameter_count() == 423_360
    assert model.active_parameter_count(top_k=1) == 277_920
    assert model.active_parameter_count(top_k=8) == model.count_parameters()


def test_sparse_forward_shapes_finite_values_and_routing_counts() -> None:
    torch.manual_seed(23)
    model = build_sparse_expert_model()
    ids = torch.tensor([[65, 66], [97, 98], [12, 13]], dtype=torch.long)
    logits, state, counts = model(ids, return_routing=True)
    assert logits.shape == (3, 2, 256)
    assert state.shape == (3, 360)
    assert counts.shape == (8,)
    assert counts.sum().item() == ids.shape[0] * ids.shape[1] * model.top_k
    assert torch.isfinite(logits).all()
    assert torch.isfinite(state).all()


def test_gradients_reach_router_and_only_activated_experts() -> None:
    torch.manual_seed(29)
    model = build_sparse_expert_model()
    ids = torch.tensor([[1, 2], [17, 18], [33, 34], [49, 50]], dtype=torch.long)
    logits, _, counts = model(ids, return_routing=True)
    logits.square().mean().backward()

    assert model.router.grad is not None
    assert torch.isfinite(model.router.grad).all()
    assert model.router.grad.abs().sum().item() > 0

    for expert_id, expert in enumerate(model.experts):
        if counts[expert_id].item() > 0:
            assert expert.down.grad is not None
            assert expert.up.grad is not None
            assert torch.isfinite(expert.down.grad).all()
            assert torch.isfinite(expert.up.grad).all()
        else:
            assert expert.down.grad is None
            assert expert.up.grad is None


def test_chunked_execution_matches_full_sequence_and_counts() -> None:
    torch.manual_seed(31)
    model = build_sparse_expert_model()
    ids = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.long)

    full_logits, full_state, full_counts = model(ids, return_routing=True)
    first_logits, state, first_counts = model(ids[:, :1], return_routing=True)
    rest_logits, state, rest_counts = model(
        ids[:, 1:], state=state, return_routing=True
    )

    assert torch.allclose(full_logits, torch.cat((first_logits, rest_logits), dim=1))
    assert torch.allclose(full_state, state)
    assert torch.equal(full_counts, first_counts + rest_counts)


def test_rejects_wrong_exact_parameter_budget() -> None:
    with pytest.raises(RuntimeError, match="parameter budget mismatch"):
        SparseExpertFoundation(
            expert_rank=201,
            expected_parameter_budget=PARAMETER_BUDGET,
        )


def test_rejects_invalid_top_k() -> None:
    with pytest.raises(ValueError, match="top_k"):
        SparseExpertFoundation(top_k=9, expected_parameter_budget=None)
