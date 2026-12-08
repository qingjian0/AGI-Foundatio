"""Ensure the machine-readable V1.0 registry matches executable model tensors."""

import json
from pathlib import Path

import pytest

from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel

REGISTRY_PATH = (
    Path(__file__).parents[1]
    / "parameters"
    / "v1.0-basic-129600"
    / "registry.json"
)
BUDGET = 129_600


@pytest.mark.parametrize(
    ("candidate_id", "model_type"),
    [
        ("foundation-a", FoundationModel),
        ("foundation-b", FoundationMemoryModel),
    ],
)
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
        assert tensor["scalar_count"] == int(
            __import__("math").prod(tensor["shape"])
        )
