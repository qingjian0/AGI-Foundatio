"""Contract tests for UAGI-025 stateful model adapters."""
from __future__ import annotations

import pytest
import torch

from agi_ai.cognitive_adapters import (
    CandidateAAdapter,
    CandidateBAdapter,
    DenseMAdapter,
    SparseMAdapter,
)


@pytest.mark.parametrize(
    "adapter_type",
    [CandidateAAdapter, CandidateBAdapter, DenseMAdapter, SparseMAdapter],
)
def test_adapter_streaming_matches_single_pass(adapter_type: type) -> None:
    torch.manual_seed(13)
    adapter = adapter_type().eval()
    tokens = torch.randint(0, 256, (1, 7), dtype=torch.long)

    adapter.reset(batch_size=1, device="cpu")
    whole = adapter.forward_tokens(tokens)

    adapter.reset(batch_size=1, device="cpu")
    first = adapter.forward_tokens(tokens[:, :3])
    second = adapter.forward_tokens(tokens[:, 3:])
    streamed = torch.cat((first, second), dim=1)

    torch.testing.assert_close(streamed, whole, rtol=1e-5, atol=1e-6)


def test_adapter_reset_prevents_state_leakage() -> None:
    torch.manual_seed(17)
    adapter = CandidateBAdapter().eval()
    tokens = torch.randint(0, 256, (1, 5), dtype=torch.long)

    adapter.reset(1, "cpu")
    first = adapter.forward_tokens(tokens)
    adapter.reset(1, "cpu")
    second = adapter.forward_tokens(tokens)

    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_sparse_adapter_reports_active_parameters_and_routing() -> None:
    adapter = SparseMAdapter().eval()
    adapter.reset(2, "cpu")
    logits = adapter.forward_tokens(torch.randint(0, 256, (2, 4)))

    assert logits.shape == (2, 4, 256)
    assert adapter.parameter_count() == 1_296_000
    assert adapter.active_parameter_count() == 423_360
    metrics = adapter.routing_metrics()
    assert metrics["routing_tokens"] == 8
    assert 0.0 <= metrics["dead_expert_fraction"] <= 1.0


def test_adapter_requires_reset_when_batch_or_device_changes() -> None:
    adapter = CandidateAAdapter().eval()
    adapter.reset(1, "cpu")
    with pytest.raises(ValueError, match="batch size changed"):
        adapter.forward_tokens(torch.zeros((2, 1), dtype=torch.long))



def test_adapter_counts_actual_model_forward_tokens_across_resets() -> None:
    adapter = CandidateAAdapter().eval()
    adapter.reset(1, "cpu")
    adapter.forward_tokens(torch.zeros((1, 3), dtype=torch.long))
    adapter.reset(1, "cpu")
    adapter.forward_tokens(torch.zeros((1, 2), dtype=torch.long))

    assert adapter.model_forward_tokens == 5
    assert adapter.model_forward_calls == 2
