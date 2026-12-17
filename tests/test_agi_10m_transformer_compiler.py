from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from agi_ai.transformer_family import (
    TransformerFamilyModel,
    UnsupportedCandidateError,
    solve_transformer_budget,
    transformer_parameter_count,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json"


def _candidate(candidate_id: str = "F10-TRF-026") -> dict:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    return next(row for row in registry["candidates"] if row["candidate_id"] == candidate_id)


def test_transformer_budget_solver_keeps_family_native_factors_and_budget() -> None:
    candidate = _candidate()
    solution = solve_transformer_budget(candidate)
    assert solution.hidden_width == 836
    assert solution.feed_forward_width == 1254
    assert solution.layer_count == 2
    assert solution.head_count == 11
    assert solution.head_dim == 76
    assert solution.context_length == 4096
    assert solution.norm_type == "layernorm"
    assert solution.attention_impl == "full_mha"
    assert solution.position_impl == "rope"
    assert solution.relative_error_pct < 1.0
    assert solution.trainable_parameters_formula == 10_019_460


def test_transformer_parameter_formula_matches_candidate_reference_formula() -> None:
    solution = solve_transformer_budget(_candidate())
    assert transformer_parameter_count(
        solution.hidden_width,
        solution.feed_forward_width,
        solution.layer_count,
        solution.norm_type,
    ) == solution.trainable_parameters_formula


def test_transformer_candidate_instantiates_with_exact_measured_parameter_count() -> None:
    model = TransformerFamilyModel(_candidate())
    manifest = model.parameter_manifest()
    assert model.count_parameters() == 10_019_460
    assert model.count_parameters() == manifest["solution"]["trainable_parameters_formula"]
    assert 9_900_000 <= model.count_parameters() <= 10_100_000
    assert manifest["tied_input_output_embedding"] is True


def test_transformer_candidate_forward_backward_and_causal_prefix() -> None:
    model = TransformerFamilyModel(_candidate())
    input_ids = torch.tensor([[11, 12, 13]], dtype=torch.long)
    logits = model(input_ids)
    assert logits.shape == (1, 3, 256)
    assert torch.isfinite(logits).all()
    logits.float().square().mean().backward()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert parameters
    assert all(parameter.grad is not None for parameter in parameters)
    assert all(torch.isfinite(parameter.grad).all() for parameter in parameters)

    model.eval()
    with torch.no_grad():
        original = model(input_ids)
        changed_future = model(torch.tensor([[11, 12, 99]], dtype=torch.long))
    assert torch.allclose(original[:, :2], changed_future[:, :2], atol=1e-5, rtol=1e-5)


def test_transformer_compiler_rejects_unimplemented_mechanisms() -> None:
    relative_position = _candidate("F10-TRF-001")
    with pytest.raises(UnsupportedCandidateError, match="position implementation"):
        solve_transformer_budget(relative_position)

    linear_attention = _candidate("F10-TRF-003")
    with pytest.raises(UnsupportedCandidateError, match="attention implementation"):
        solve_transformer_budget(linear_attention)
