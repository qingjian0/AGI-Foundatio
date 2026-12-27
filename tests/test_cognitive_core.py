from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from agi_ai.cognitive_core import (
    ACTION_COUNT,
    COGNITIVE_PARAMETER_BUDGET,
    MEMORY_SLOTS,
    MODULE_BUDGETS,
    OBSERVATION_SIZE,
    ACognitiveCore,
)


def test_cognitive_core_has_exact_budget_and_tensor_ownership() -> None:
    model = ACognitiveCore()
    manifest = model.parameter_manifest()
    assert model.count_parameters() == COGNITIVE_PARAMETER_BUDGET == 129_600
    assert manifest["trainable_scalars"] == 129_600
    assert manifest["module_counts"] == MODULE_BUDGETS
    assert sum(manifest["module_counts"].values()) == 129_600
    assert manifest["runtime_memory_parameters"] == 0
    assert manifest["external_pretrained_components"] is False
    tensor_names = [item["name"] for item in manifest["tensors"]]
    assert len(tensor_names) == len(set(tensor_names))
    assert sum(item["numel"] for item in manifest["tensors"]) == 129_600


def test_cognitive_loop_updates_memory_predicts_and_selects_actions() -> None:
    torch.manual_seed(23)
    model = ACognitiveCore()
    state = None
    outputs = []
    for step in range(3):
        observation = torch.randn(2, OBSERVATION_SIZE) + step * 0.25
        output, state = model.step(observation, state)
        outputs.append(output)

    assert state is not None
    assert state.memory.shape == (2, MEMORY_SLOTS, 128)
    assert state.memory_valid.sum(dim=-1).tolist() == [3, 3]
    assert state.cursor == 3
    assert state.previous_prediction is not None
    assert outputs[-1].action_logits.shape == (2, ACTION_COUNT)
    assert outputs[-1].plan_scores.shape == (2, ACTION_COUNT, 7)
    assert outputs[-1].predicted_observation.shape == (2, OBSERVATION_SIZE)
    assert outputs[-1].retrieval_weights.shape == (2, MEMORY_SLOTS)
    assert torch.allclose(
        outputs[-1].retrieval_weights.sum(dim=-1),
        torch.ones(2),
        atol=1.0e-6,
    )
    assert torch.isfinite(outputs[-1].predicted_observation).all()
    assert torch.isfinite(outputs[-1].uncertainty).all()


def test_all_cognitive_tensors_have_finite_nonzero_gradients() -> None:
    torch.manual_seed(29)
    model = ACognitiveCore()
    state = None
    outputs = []
    for step in range(3):
        observation = torch.randn(2, OBSERVATION_SIZE) + step * 0.4
        output, state = model.step(observation, state)
        outputs.append(output)

    loss = sum(
        item.action_logits.square().mean()
        + item.plan_scores.square().mean()
        + item.predicted_observation.square().mean()
        + item.value.square().mean()
        + item.uncertainty.square().mean()
        + item.revision_strength.square().mean()
        + item.revision_confidence.square().mean()
        + item.perception_confidence.square().mean()
        for item in outputs
    )
    loss.backward()

    missing = [
        name for name, parameter in model.named_parameters()
        if parameter.grad is None
    ]
    non_finite = [
        name for name, parameter in model.named_parameters()
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
    ]
    zero = [
        name for name, parameter in model.named_parameters()
        if parameter.grad is not None and torch.count_nonzero(parameter.grad) == 0
    ]
    assert not missing, f"parameters without gradients: {missing}"
    assert not non_finite, f"parameters with non-finite gradients: {non_finite}"
    assert not zero, f"parameters with zero gradients: {zero}"


def test_rejects_invalid_observation_contract() -> None:
    model = ACognitiveCore()
    with pytest.raises(ValueError):
        model.step(torch.zeros(2, OBSERVATION_SIZE + 1))
    with pytest.raises(TypeError):
        model.step(torch.zeros(2, OBSERVATION_SIZE, dtype=torch.long))
