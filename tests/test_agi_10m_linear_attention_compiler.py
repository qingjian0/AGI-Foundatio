from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from agi_ai.linear_attention_family import (
    LinearAttentionFamilyModel,
    LinearAttentionLayerState,
    UnsupportedLinearAttentionCandidateError,
    linear_attention_parameter_count,
    solve_linear_attention_budget,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json"


def _candidate(candidate_id: str = "F10-LIN-019") -> dict:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    return next(row for row in registry["candidates"] if row["candidate_id"] == candidate_id)


def test_linear_attention_budget_solver_preserves_family_native_mechanisms() -> None:
    solution = solve_linear_attention_budget(_candidate())
    assert solution.hidden_width == 677
    assert solution.feature_dim == 384
    assert solution.feed_forward_width == 1354
    assert solution.layer_count == 3
    assert solution.context_length == 2048
    assert solution.kernel_map == "elu_plus_one"
    assert solution.recurrent_update == "additive_accumulator"
    assert solution.position == "none"
    assert solution.trainable_parameters_formula == 10_000_917
    assert solution.relative_error_pct < 0.01


def test_linear_attention_formula_matches_instantiated_parameters_and_state_manifest() -> None:
    model = LinearAttentionFamilyModel(_candidate())
    manifest = model.parameter_manifest()
    assert model.count_parameters() == 10_000_917
    assert model.count_parameters() == manifest["solution"]["trainable_parameters_formula"]
    assert manifest["tied_input_output_embedding"] is True
    assert manifest["runtime_state_elements_per_sequence"] == 781_056
    assert manifest["runtime_state_bytes_per_sequence_float32"] == 3_124_224


def test_linear_attention_forward_backward_and_causal_prefix_invariance() -> None:
    model = LinearAttentionFamilyModel(_candidate())
    tokens = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.long)
    logits = model(tokens)
    assert logits.shape == (2, 3, 256)
    assert torch.isfinite(logits).all()
    logits.float().square().mean().backward()
    parameters = [p for p in model.parameters() if p.requires_grad]
    assert parameters
    assert all(p.grad is not None for p in parameters)
    assert all(torch.isfinite(p.grad).all() for p in parameters)

    model.eval()
    with torch.no_grad():
        full = model(torch.tensor([[11, 12, 13]], dtype=torch.long))
        changed = model(torch.tensor([[11, 12, 99]], dtype=torch.long))
    assert torch.allclose(full[:, :2], changed[:, :2], atol=1e-5, rtol=1e-5)


def test_linear_attention_chunked_stream_matches_full_sequence_and_state_carries() -> None:
    model = LinearAttentionFamilyModel(_candidate())
    model.eval()
    tokens = torch.tensor([[11, 12, 13, 14]], dtype=torch.long)
    with torch.no_grad():
        full, full_state = model(tokens, return_state=True)
        left, state = model(tokens[:, :2], return_state=True)
        right, chunked_state = model(tokens[:, 2:], state, return_state=True)
    assert torch.allclose(full, torch.cat((left, right), dim=1), atol=1e-5, rtol=1e-5)
    for full_layer, chunk_layer in zip(full_state.layers, chunked_state.layers, strict=True):
        # Different chunk boundaries change FP32 reduction order; allow the measured ~1e-5 state roundoff.
        assert torch.allclose(full_layer.accumulator, chunk_layer.accumulator, atol=2e-5, rtol=1e-5)
        assert torch.allclose(full_layer.normalizer, chunk_layer.normalizer, atol=1e-5, rtol=1e-5)


def test_linear_attention_state_reset_batch_isolation_and_long_run() -> None:
    model = LinearAttentionFamilyModel(_candidate())
    model.eval()
    tokens = torch.tensor([[11, 12, 13, 14], [21, 22, 23, 24]], dtype=torch.long)
    with torch.no_grad():
        batched = model(tokens)
        reset = model(tokens, model.initial_state(batch_size=2))
        first = model(tokens[:1])
        second = model(tokens[1:])
        long_tokens = torch.arange(128, dtype=torch.long).remainder(256).unsqueeze(0)
        long_logits, long_state = model(long_tokens, return_state=True)

    assert torch.allclose(batched, reset, atol=1e-6, rtol=1e-6)
    assert torch.allclose(batched[:1], first, atol=1e-5, rtol=1e-5)
    assert torch.allclose(batched[1:], second, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(long_logits).all()
    assert all(torch.isfinite(layer.accumulator).all() for layer in long_state.layers)
    assert all(torch.isfinite(layer.normalizer).all() for layer in long_state.layers)


def test_linear_attention_compiler_rejects_unimplemented_mechanisms() -> None:
    delta_rule = _candidate("F10-LIN-002")
    with pytest.raises(UnsupportedLinearAttentionCandidateError, match="kernel_map"):
        solve_linear_attention_budget(delta_rule)
    position_encoded = _candidate("F10-LIN-004")
    with pytest.raises(UnsupportedLinearAttentionCandidateError, match="recurrent_update"):
        solve_linear_attention_budget(position_encoded)


def test_linear_attention_parameter_count_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError):
        linear_attention_parameter_count(0, 384, 1354, 3)



def test_linear_attention_vectorized_scan_matches_step_recurrence_and_gradients() -> None:
    torch.manual_seed(29)
    model = LinearAttentionFamilyModel(_candidate())
    block = model.blocks[0]
    batch_size, sequence_length = 2, 5
    hidden = torch.randn(batch_size, sequence_length, block.width, requires_grad=True)
    initial = block.initial_state(
        batch_size, device=hidden.device, dtype=hidden.dtype
    )
    initial_accumulator = torch.rand_like(initial.accumulator) * 0.01
    initial_normalizer = torch.rand_like(initial.normalizer) * 0.01

    reference_state = LinearAttentionLayerState(
        initial_accumulator.clone(), initial_normalizer.clone()
    )
    reference_outputs = []
    for token_hidden in hidden.unbind(dim=1):
        token_output, reference_state = block.step(token_hidden, reference_state)
        reference_outputs.append(token_output)
    reference_hidden = torch.stack(reference_outputs, dim=1)
    reference_loss = (
        reference_hidden.square().mean()
        + reference_state.accumulator.square().mean() * 1e-8
        + reference_state.normalizer.square().mean() * 1e-8
    )
    reference_loss.backward()
    reference_parameter_gradients = [
        parameter.grad.detach().clone() for parameter in block.parameters()
    ]
    reference_input_gradient = hidden.grad.detach().clone()

    block.zero_grad(set_to_none=True)
    hidden.grad = None
    actual_hidden, actual_accumulator, actual_normalizer = block.scan_chunk(
        hidden,
        initial_accumulator,
        initial_normalizer,
    )
    actual_loss = (
        actual_hidden.square().mean()
        + actual_accumulator.square().mean() * 1e-8
        + actual_normalizer.square().mean() * 1e-8
    )
    actual_loss.backward()

    assert torch.allclose(actual_hidden, reference_hidden, atol=2e-5, rtol=2e-5)
    assert torch.allclose(
        actual_accumulator, reference_state.accumulator, atol=2e-5, rtol=2e-5
    )
    assert torch.allclose(
        actual_normalizer, reference_state.normalizer, atol=2e-5, rtol=2e-5
    )
    assert torch.allclose(hidden.grad, reference_input_gradient, atol=5e-5, rtol=5e-5)
    for parameter, reference_gradient in zip(
        block.parameters(), reference_parameter_gradients, strict=True
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.allclose(
            parameter.grad, reference_gradient, atol=5e-5, rtol=5e-5
        )


def test_linear_attention_chunk_checkpoint_matches_eager_logits_and_gradients() -> None:
    torch.manual_seed(17)
    eager = LinearAttentionFamilyModel(
        _candidate(), activation_checkpoint_chunk_size=None
    )
    checkpointed = LinearAttentionFamilyModel(
        _candidate(), activation_checkpoint_chunk_size=2
    )
    checkpointed.load_state_dict(eager.state_dict())
    tokens = torch.tensor([[11, 12, 13, 14, 15]], dtype=torch.long)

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

    checkpoint_manifest = checkpointed.parameter_manifest()["activation_checkpoint"]
    assert checkpoint_manifest["enabled_by_default"] is True
    assert checkpoint_manifest["chunk_size_tokens"] == 2
    assert checkpoint_manifest["context_chunks"] == 1024


def test_linear_attention_rejects_invalid_checkpoint_chunk_size() -> None:
    with pytest.raises(ValueError, match="activation_checkpoint_chunk_size"):
        LinearAttentionFamilyModel(_candidate(), activation_checkpoint_chunk_size=0)


def test_100m_reference_budget_instantiates_exact_parameter_count_on_meta_device() -> None:
    candidate = {
        "family": "linear_attention",
        "parameter_target": 100_000_000,
        "parameter_tolerance_pct": 1.0,
        "factors": {
            "kernel_map": "elu_plus_one",
            "feature_dim": 384,
            "recurrent_update": "additive_accumulator",
            "position": "none",
            "depth": 3,
            "context": 2048,
        },
    }
    solution = solve_linear_attention_budget(candidate)
    assert solution.hidden_width == 2286
    assert solution.feed_forward_width == 4572
    assert solution.trainable_parameters_formula == 99_971_370
    assert solution.relative_error_pct == pytest.approx(0.02863)

    # Meta tensors exercise the real module constructor and parameter shapes
    # without allocating roughly 400 MB of model weights in CI.
    with torch.device("meta"):
        model = LinearAttentionFamilyModel(candidate)
    manifest = model.parameter_manifest()
    assert model.count_parameters() == 99_971_370
    assert manifest["trainable_parameters"] == 99_971_370
    assert manifest["runtime_state_elements_per_sequence"] == 2_634_624
    assert manifest["runtime_state_bytes_per_sequence_float32"] == 10_538_496
