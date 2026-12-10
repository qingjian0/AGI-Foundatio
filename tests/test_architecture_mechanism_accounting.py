from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from agi_ai.architecture_modules import (
    MemoryController,
    RetrievalFusion,
    SSMBlock,
    TransformerBlock,
)


def test_memory_read_write_path_respects_fifo_capacity() -> None:
    torch.manual_seed(41)
    memory = MemoryController(width=8, depth=1, memory_slots=2).eval()
    read_lengths: list[int] = []
    writes: list[torch.Tensor] = []
    read_handle = memory.read_write[1].register_forward_pre_hook(
        lambda _module, args: read_lengths.append(args[0].shape[1])
    )
    write_handle = memory.read_write[2].register_forward_hook(
        lambda _module, _args, output: writes.append(output.detach())
    )
    with torch.no_grad():
        output = memory(torch.randn(2, 7, 8))
    read_handle.remove()
    write_handle.remove()

    assert output.shape == (2, 7, 8)
    assert read_lengths == [1, 2, 2, 2, 2, 2]
    assert len(writes) == 7


def test_retrieval_uses_exact_top_four_and_empty_index_falls_back() -> None:
    fusion = RetrievalFusion(width=8, learned=False, cross_attention=False).eval()
    for layer in fusion.fusion:
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    query = torch.tensor([[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
    index = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.4, 0.916515, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    normalized = F.normalize(index, dim=-1)
    scores = F.normalize(query, dim=-1) @ normalized.T
    values, indices = scores.topk(4, dim=-1)
    weights = torch.softmax(values, dim=-1)
    expected = query + torch.sum(normalized[indices] * weights.unsqueeze(-1), dim=-2)
    with torch.no_grad():
        actual = fusion(query, index)
        no_index = fusion(query, None)
        empty_index = fusion(query, torch.empty(0, 8))

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(no_index, empty_index)


def test_transformer_rope_local_attention_and_rms_norm_change_computation() -> None:
    torch.manual_seed(43)
    x = torch.randn(2, 11, 16)
    baseline = TransformerBlock(16, 32, position="none", attention="full").eval()
    rope = TransformerBlock(16, 32, position="rope", attention="full").eval()
    rope.load_state_dict(copy.deepcopy(baseline.state_dict()))
    local = TransformerBlock(16, 32, position="none", attention="local", window=2).eval()
    local.load_state_dict(copy.deepcopy(baseline.state_dict()))
    rms = TransformerBlock(16, 32, position="none", attention="full", norm_kind="rms").eval()
    rms.load_state_dict(copy.deepcopy(baseline.state_dict()))
    with torch.no_grad():
        expected = baseline(x)
        rope_output = rope(x)
        local_output = local(x)
        rms_output = rms(x)

    assert not torch.allclose(expected, rope_output)
    assert not torch.allclose(expected, local_output)
    assert not torch.allclose(expected, rms_output)


def test_ssm_scan_modes_remain_finite_on_long_high_magnitude_sequences() -> None:
    torch.manual_seed(47)
    x = torch.randn(2, 96, 16) * 8.0
    for mode in ("sequential", "chunked", "parallel"):
        block = SSMBlock(16, 8, 4, scan_mode=mode)
        output = block(x)
        output.square().mean().backward()
        assert torch.isfinite(output).all()
        gradients = [parameter.grad for parameter in block.parameters()]
        assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
