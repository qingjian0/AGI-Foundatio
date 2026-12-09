from __future__ import annotations

import pytest
import torch

from scripts.diagnose_a_expanded import summarize_routing


def test_balanced_routing_has_full_load_and_high_entropy() -> None:
    probabilities = torch.full((4, 4), 0.25)
    selected = torch.tensor([0, 1, 2, 3])
    report = summarize_routing(
        probabilities,
        selected,
        (10, 10, 10, 10),
        core_parameters=100,
        router_parameters=16,
    )
    assert report["expert_token_counts"] == [1, 1, 1, 1]
    assert report["dead_expert_count"] == 0
    assert report["max_expert_load_share"] == 0.25
    assert report["normalized_router_entropy"] == pytest.approx(1.0)
    assert report["average_unique_active_parameters_per_token"] == 7316


def test_collapsed_routing_reports_dead_experts_and_zero_entropy() -> None:
    probabilities = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    selected = torch.tensor([0, 0])
    report = summarize_routing(
        probabilities,
        selected,
        (10, 20, 30),
        core_parameters=100,
        router_parameters=12,
    )
    assert report["expert_token_counts"] == [2, 0, 0]
    assert report["dead_expert_count"] == 2
    assert report["max_expert_load_share"] == 1.0
    assert report["normalized_router_entropy"] == pytest.approx(0.0, abs=1e-9)


def test_routing_summary_rejects_empty_trace() -> None:
    with pytest.raises(ValueError, match="at least one token"):
        summarize_routing(torch.empty((0, 2)), torch.empty((0,), dtype=torch.long), (10, 10))
