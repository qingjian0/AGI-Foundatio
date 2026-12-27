from __future__ import annotations

import torch

from agi_ai.expanded import (
    EXPANDED_PARAMETER_BUDGET,
    EXPANSION_PARAMETER_BUDGET,
    AExpandedModel,
)
from agi_ai.foundation import FoundationModel


def test_a_expanded_exact_budget_core_preservation_and_sparse_gradient() -> None:
    torch.manual_seed(17)
    core_reference = FoundationModel()
    expanded = AExpandedModel()
    expanded.core.load_state_dict(core_reference.state_dict())

    assert core_reference.count_parameters() == 129_600
    assert expanded.count_parameters() == EXPANDED_PARAMETER_BUDGET == 129_600_000
    manifest = expanded.parameter_manifest()
    assert manifest["core_parameters"] == 129_600
    assert manifest["expert_parameters"] + manifest["router_parameters"] == EXPANSION_PARAMETER_BUDGET
    assert sum(manifest["expert_widths"]) == 179_815

    tokens = torch.tensor([[ord("Q")]], dtype=torch.long)
    expected_logits, expected_state = core_reference(tokens)
    actual_logits, actual_state = expanded(tokens)
    assert torch.equal(actual_logits, expected_logits)
    assert torch.equal(actual_state, expected_state)

    loss = actual_logits.square().mean()
    loss.backward()
    assert expanded.core.embedding.weight.grad is not None
    assert torch.isfinite(expanded.core.embedding.weight.grad).all()
    route_input = core_reference.embedding(tokens[:, 0])
    selected = int((route_input @ expanded.router.t()).argmax(dim=-1).item())
    active_up_grad = expanded.experts[selected].up.grad
    assert active_up_grad is not None
    assert torch.isfinite(active_up_grad).all()
