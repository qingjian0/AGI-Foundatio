from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from agi_ai.ssm_family import (
    DiagonalSSMFamilyModel,
    UnsupportedSSMCandidateError,
    solve_ssm_budget,
    ssm_parameter_count,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json"


def _candidate(candidate_id: str = "F10-SSM-001") -> dict:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    return next(row for row in registry["candidates"] if row["candidate_id"] == candidate_id)


def test_ssm_budget_solver_fits_ten_million_parameters() -> None:
    solution = solve_ssm_budget(_candidate())
    assert solution.hidden_width == 1244
    assert solution.state_dim == 32
    assert solution.depth == 3
    assert solution.conv_kernel == 4
    assert solution.scan_algorithm == "chunked_sequential"
    assert solution.dt_parameterization == "fixed_dt"
    assert solution.trainable_parameters_formula == 10_001_760
    assert solution.relative_error_pct < 1.0


def test_ssm_formula_matches_instantiated_pytorch_parameters() -> None:
    model = DiagonalSSMFamilyModel(_candidate())
    manifest = model.parameter_manifest()
    assert model.count_parameters() == 10_001_760
    assert model.count_parameters() == manifest["solution"]["trainable_parameters_formula"]
    assert manifest["tied_input_output_embedding"] is True


def test_ssm_forward_backward_and_causal_prefix_invariance() -> None:
    model = DiagonalSSMFamilyModel(_candidate())
    tokens = torch.tensor([[11, 12, 13]], dtype=torch.long)
    logits = model(tokens)
    assert logits.shape == (1, 3, 256)
    assert torch.isfinite(logits).all()
    logits.float().square().mean().backward()
    parameters = [p for p in model.parameters() if p.requires_grad]
    assert all(p.grad is not None for p in parameters)
    assert all(torch.isfinite(p.grad).all() for p in parameters)
    model.eval()
    with torch.no_grad():
        left = model(tokens)
        changed = model(torch.tensor([[11, 12, 99]], dtype=torch.long))
    assert torch.allclose(left[:, :2], changed[:, :2], atol=1e-5, rtol=1e-5)


def test_ssm_activation_checkpoint_matches_eager_logits_and_gradients() -> None:
    torch.manual_seed(41)
    candidate = _candidate()
    eager = DiagonalSSMFamilyModel(candidate, activation_checkpoint_chunk_size=None)
    checkpointed = DiagonalSSMFamilyModel(candidate, activation_checkpoint_chunk_size=2)
    checkpointed.load_state_dict(eager.state_dict())
    tokens = torch.tensor([[11, 12, 13, 14, 15, 16, 17]], dtype=torch.long)

    eager_logits = eager(tokens)
    checkpointed_logits = checkpointed(tokens)
    assert torch.allclose(eager_logits, checkpointed_logits, atol=1e-6, rtol=1e-5)

    eager_logits.float().square().mean().backward()
    checkpointed_logits.float().square().mean().backward()
    for eager_parameter, checkpoint_parameter in zip(
        eager.parameters(), checkpointed.parameters(), strict=True
    ):
        assert eager_parameter.grad is not None
        assert checkpoint_parameter.grad is not None
        assert torch.isfinite(checkpoint_parameter.grad).all()
        assert torch.allclose(
            eager_parameter.grad, checkpoint_parameter.grad, atol=1e-5, rtol=1e-4
        )

    manifest = checkpointed.parameter_manifest()
    assert manifest["activation_checkpoint"] == {
        "enabled_by_default": True,
        "chunk_size_tokens": 2,
    }


def test_ssm_rejects_invalid_activation_checkpoint_chunk_size() -> None:
    with pytest.raises(ValueError, match="activation_checkpoint_chunk_size"):
        DiagonalSSMFamilyModel(_candidate(), activation_checkpoint_chunk_size=0)


def test_ssm_compiler_rejects_unimplemented_scan_and_variant() -> None:
    unsupported_scan = _candidate("F10-SSM-002")
    with pytest.raises(UnsupportedSSMCandidateError, match="scan_algorithm"):
        solve_ssm_budget(unsupported_scan)
    unsupported_variant = _candidate("F10-SSM-004")
    with pytest.raises(UnsupportedSSMCandidateError, match="ssm_variant"):
        solve_ssm_budget(unsupported_variant)


def test_ssm_parameter_count_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError):
        ssm_parameter_count(0, 32, 3, 4)
