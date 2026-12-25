"""Ensure the machine-readable V1.0 registry matches executable model tensors."""

import json
import math
from pathlib import Path

import pytest
import torch

from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel

REGISTRY_PATH = (
    Path(__file__).parents[1]
    / "parameters"
    / "v1.0-basic-129600"
    / "registry.json"
)
BUDGET = 129_600
CANDIDATES = [
    ("foundation-a", FoundationModel),
    ("foundation-b", FoundationMemoryModel),
]


@pytest.mark.parametrize(("candidate_id", "model_type"), CANDIDATES)
def test_registry_matches_executable_candidate(candidate_id, model_type):
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    candidate = next(
        item for item in registry["candidates"] if item["id"] == candidate_id
    )
    model = model_type()
    actual = {
        name: tuple(parameter.shape)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    declared = {
        tensor["name"]: tuple(tensor["shape"])
        for tensor in candidate["tensors"]
        if tensor["trainable"]
    }

    assert candidate["total"] == BUDGET
    assert sum(tensor["scalar_count"] for tensor in candidate["tensors"]) == BUDGET
    assert declared == actual
    assert model.count_parameters() == BUDGET
    for tensor in candidate["tensors"]:
        assert tensor["scalar_count"] == math.prod(tensor["shape"])


@pytest.mark.parametrize(("candidate_id", "model_type"), CANDIDATES)
def test_every_registered_tensor_receives_finite_gradients(candidate_id, model_type):
    del candidate_id  # The model class is the executable identity under test.
    model = model_type()
    input_ids = torch.tensor([[11, 29, 47, 83]], dtype=torch.long)
    logits = model(input_ids)[0]
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, 256),
        input_ids[:, 1:].reshape(-1),
    )
    loss.backward()

    assert torch.isfinite(loss)
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"{name} did not receive a gradient"
        assert torch.isfinite(parameter.grad).all(), f"{name} has non-finite gradients"


def test_extended_registry_preserves_exact_target_without_claiming_implementation():
    extended_path = (
        Path(__file__).parents[1]
        / "parameters"
        / "v2.0-extended-129600000"
        / "registry.json"
    )
    registry = json.loads(extended_path.read_text(encoding="utf-8"))
    budget = registry["budget"]

    assert budget["exact_total"] == 129_600_000
    assert budget["foundation_exact_total"] == BUDGET
    assert budget["exact_multiplier_over_foundation"] == 1000
    assert budget["exact_total"] == budget["foundation_exact_total"] * 1000
    assert budget["allocated_trainable_scalars"] == 0
    assert budget["unallocated_trainable_scalars"] == 129_600_000
    assert registry["architecture"]["status"] == "not_selected"
    assert registry["architecture"]["candidates"] == []
    assert registry["implementation_boundary"] == {
        "model_implemented": False,
        "checkpoint_exists": False,
        "capability_validated": False,
        "note": "This registry reserves the exact Extended parameter budget. It is not an architecture or trained model.",
    }
