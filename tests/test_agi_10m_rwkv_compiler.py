from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from agi_ai.rwkv_family import (
    RWKVFamilyModel,
    UnsupportedRWKVCandidateError,
    rwkv_parameter_count,
    solve_rwkv_budget,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json"


def _candidate(candidate_id: str = "F10-RWKV-003") -> dict:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    return next(row for row in registry["candidates"] if row["candidate_id"] == candidate_id)


def test_rwkv_budget_solver_fits_ten_million_parameters() -> None:
    solution = solve_rwkv_budget(_candidate())
    assert solution.hidden_width == 384
    assert solution.feed_forward_width == 794
    assert solution.layer_count == 6
    assert solution.head_count == 4
    assert solution.head_size == 96
    assert solution.trainable_parameters_formula == 10_001_820
    assert solution.relative_error_pct < 0.1


def test_rwkv_formula_matches_instantiated_parameters_and_reports_state() -> None:
    model = RWKVFamilyModel(_candidate())
    manifest = model.parameter_manifest()
    assert model.count_parameters() == 10_001_820
    assert model.count_parameters() == manifest["solution"]["trainable_parameters_formula"]
    assert manifest["tied_input_output_embedding"] is True
    assert manifest["state_elements_per_sequence"] == 225_792
    assert manifest["state_bytes_per_sequence_float32"] == 903_168


def test_rwkv_forward_backward_and_causal_prefix_invariance() -> None:
    model = RWKVFamilyModel(_candidate())
    tokens = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.long)
    logits = model(tokens)
    assert logits.shape == (2, 3, 256)
    assert torch.isfinite(logits).all()
    logits.float().square().mean().backward()
    parameters = [p for p in model.parameters() if p.requires_grad]
    assert all(p.grad is not None for p in parameters)
    assert all(torch.isfinite(p.grad).all() for p in parameters)

    model.eval()
    with torch.no_grad():
        left = model(tokens)
        changed = model(torch.tensor([[11, 12, 99], [21, 22, 88]], dtype=torch.long))
    assert torch.allclose(left[:, :2], changed[:, :2], atol=1e-5, rtol=1e-5)


def test_rwkv_chunked_stream_matches_full_sequence_and_state_carries() -> None:
    model = RWKVFamilyModel(_candidate())
    model.eval()
    tokens = torch.tensor([[11, 12, 13, 14]], dtype=torch.long)
    with torch.no_grad():
        full, full_state = model(tokens, return_state=True)
        left, state = model(tokens[:, :2], return_state=True)
        right, chunked_state = model(tokens[:, 2:], state, return_state=True)
    assert torch.allclose(full, torch.cat((left, right), dim=1), atol=2e-5, rtol=2e-5)
    for a, b in zip(full_state.layers, chunked_state.layers):
        assert torch.allclose(a.time_shift, b.time_shift, atol=2e-5, rtol=2e-5)
        assert torch.allclose(a.wkv, b.wkv, atol=2e-5, rtol=2e-5)
        assert torch.allclose(a.channel_shift, b.channel_shift, atol=2e-5, rtol=2e-5)


def test_rwkv_state_reset_batch_isolation_and_bounded_long_run() -> None:
    model = RWKVFamilyModel(_candidate())
    model.eval()
    tokens = torch.tensor([[11, 12, 13, 14], [21, 22, 23, 24]], dtype=torch.long)
    with torch.no_grad():
        batched = model(tokens)
        reset = model(tokens, model.initial_state(batch_size=2))
        changed = tokens.clone()
        changed[1, 2:] = torch.tensor([99, 98])
        changed_batch = model(changed)
        long_tokens = (
            torch.arange(128, dtype=torch.long).remainder(256).unsqueeze(0).repeat(2, 1)
        )
        long_logits, long_state = model(long_tokens, return_state=True)
        probe = torch.randn(8, model.solution.hidden_width) * 1e4
        decay = model.blocks[0]._decay_values(probe)

    assert torch.allclose(batched, reset, atol=1e-6, rtol=1e-6)
    assert torch.allclose(batched[0], changed_batch[0], atol=1e-5, rtol=1e-5)
    assert torch.isfinite(long_logits).all()
    assert all(torch.isfinite(layer.time_shift).all() for layer in long_state.layers)
    assert all(torch.isfinite(layer.wkv).all() for layer in long_state.layers)
    assert all(torch.isfinite(layer.channel_shift).all() for layer in long_state.layers)
    assert torch.isfinite(decay).all()
    assert torch.all(decay > 0.0)
    assert torch.all(decay < 1.0)


def test_rwkv_compiler_rejects_unsupported_mechanisms() -> None:
    unsupported = _candidate("F10-RWKV-001")
    with pytest.raises(UnsupportedRWKVCandidateError, match="time_mix"):
        solve_rwkv_budget(unsupported)


def test_rwkv_parameter_count_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError):
        rwkv_parameter_count(385, 794, 6, 96)


def _tokenwise_reference(model, tokens):
    state = model.initial_state(batch_size=tokens.shape[0])
    outputs = []
    for position in range(tokens.shape[1]):
        x = model.embedding(tokens[:, position])
        next_layers = []
        for block, layer_state in zip(model.blocks, state.layers):
            x, next_state = block.step(x, layer_state)
            next_layers.append(next_state)
        state = type(state)(tuple(next_layers))
        outputs.append(torch.nn.functional.linear(model.final_norm(x), model.embedding.weight))
    return torch.stack(outputs, dim=1), state


def test_rwkv_vectorized_checkpointed_path_matches_tokenwise_outputs_states_and_gradients() -> None:
    reference = RWKVFamilyModel(_candidate(), activation_checkpoint_chunk_size=None)
    optimized = RWKVFamilyModel(_candidate(), activation_checkpoint_chunk_size=2)
    optimized.load_state_dict(reference.state_dict())
    reference.train()
    optimized.train()
    tokens = torch.tensor([[11, 12, 13, 14, 15]], dtype=torch.long)

    reference_logits, reference_state = _tokenwise_reference(reference, tokens)
    optimized_logits, optimized_state = optimized(tokens, return_state=True)
    assert torch.allclose(reference_logits, optimized_logits, atol=2e-5, rtol=2e-5)
    for expected, actual in zip(reference_state.layers, optimized_state.layers):
        assert torch.allclose(expected.time_shift, actual.time_shift, atol=2e-5, rtol=2e-5)
        assert torch.allclose(expected.wkv, actual.wkv, atol=2e-5, rtol=2e-5)
        assert torch.allclose(expected.channel_shift, actual.channel_shift, atol=2e-5, rtol=2e-5)

    reference_logits.square().mean().backward()
    optimized_logits.square().mean().backward()
    for (name_ref, param_ref), (name_opt, param_opt) in zip(
        reference.named_parameters(), optimized.named_parameters()
    ):
        assert name_ref == name_opt
        assert param_ref.grad is not None and param_opt.grad is not None
        assert torch.allclose(param_ref.grad, param_opt.grad, atol=3e-4, rtol=3e-4), name_ref
