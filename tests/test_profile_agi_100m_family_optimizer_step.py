from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from scripts.profile_agi_100m_family_optimizer_step import optimizer_state_summary


def test_optimizer_state_summary_counts_adamw_moments_and_steps() -> None:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)

    empty = optimizer_state_summary(optimizer)
    assert empty["state_tensor_count"] == 0
    assert empty["total_state_tensor_bytes"] == 0

    loss = model(torch.ones(3, 4)).square().mean()
    loss.backward()
    optimizer.step()

    summary = optimizer_state_summary(optimizer)
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )
    assert summary["state_bytes_by_key"]["exp_avg"] == parameter_bytes
    assert summary["state_bytes_by_key"]["exp_avg_sq"] == parameter_bytes
    assert summary["state_tensor_count"] == 3 * len(list(model.parameters()))
    assert summary["total_state_tensor_bytes"] >= 2 * parameter_bytes
