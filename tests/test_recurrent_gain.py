from __future__ import annotations

import pytest
import torch

from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel


@pytest.mark.parametrize(
    "factory",
    [
        lambda gain: FoundationModel(recurrent_gain=gain),
        lambda gain: FoundationMemoryModel(recurrent_gain=gain),
    ],
)
def test_recurrent_gain_does_not_change_trainable_parameter_budget(factory) -> None:
    baseline = factory(1.0)
    scaled = factory(0.1)
    assert sum(p.numel() for p in baseline.parameters() if p.requires_grad) == 129_600
    assert sum(p.numel() for p in scaled.parameters() if p.requires_grad) == 129_600
    assert scaled.recurrent_gain == 0.1


@pytest.mark.parametrize(
    "factory",
    [
        lambda gain: FoundationModel(recurrent_gain=gain),
        lambda gain: FoundationMemoryModel(recurrent_gain=gain),
    ],
)
@pytest.mark.parametrize("gain", [-0.1, 1.1, float("inf"), float("nan")])
def test_recurrent_gain_rejects_invalid_values(factory, gain) -> None:
    with pytest.raises(ValueError, match="recurrent_gain"):
        factory(gain)


def test_recurrent_gain_changes_dynamics_without_adding_parameters() -> None:
    torch.manual_seed(7)
    baseline = FoundationModel(recurrent_gain=1.0)
    torch.manual_seed(7)
    scaled = FoundationModel(recurrent_gain=0.1)
    inputs = torch.tensor([[65, 66, 67]], dtype=torch.long)
    baseline_logits, _ = baseline(inputs)
    scaled_logits, _ = scaled(inputs)
    assert not torch.allclose(baseline_logits, scaled_logits)
    assert baseline.count_parameters() == scaled.count_parameters() == 129_600

 
def test_memory_capacity_is_runtime_only_and_preserves_parameter_budget() -> None:
    model = FoundationMemoryModel(memory_capacity=256, recurrent_gain=0.05)
    assert model.memory_capacity == 256
    assert model.count_parameters() == 129_600
