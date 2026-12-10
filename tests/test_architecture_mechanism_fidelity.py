from __future__ import annotations

import copy

import pytest
import torch

from agi_ai.architecture_modules import (
    IterativeCore,
    MemoryController,
    MoEBlock,
    RetrievalFusion,
    SSMBlock,
    TransformerBlock,
)


@pytest.mark.parametrize(
    ("attention", "position"),
    [
        ("full", "rope"),
        ("local", "alibi"),
        ("chunked", "none"),
        ("linear", "none"),
        ("linear", "relative"),
    ],
)
def test_transformer_attention_variants_are_causal(
    attention: str, position: str
) -> None:
    torch.manual_seed(11)
    block = TransformerBlock(
        width=16,
        ffn=32,
        relative_context=12 if position == "relative" else None,
        position=position,
        attention=attention,
        window=4 if attention in {"local", "chunked"} else None,
    ).eval()
    original = torch.randn(2, 9, 16)
    changed = original.clone()
    changed[:, 6:] += torch.randn_like(changed[:, 6:]) * 5
    with torch.no_grad():
        left, right = block(original), block(changed)
    torch.testing.assert_close(left[:, :6], right[:, :6], atol=1e-6, rtol=1e-6)


def test_ssm_scan_modes_match_the_sequential_reference() -> None:
    torch.manual_seed(19)
    reference = SSMBlock(16, 8, 4, scan_mode="sequential").eval()
    x = torch.randn(2, 13, 16)
    for mode in ("chunked", "parallel"):
        candidate = SSMBlock(16, 8, 4, scan_mode=mode).eval()
        candidate.load_state_dict(copy.deepcopy(reference.state_dict()))
        with torch.no_grad():
            expected, actual = reference(x), candidate(x)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_memory_is_per_example_and_writes_each_token() -> None:
    torch.manual_seed(23)
    memory = MemoryController(width=8, depth=1, memory_slots=2).eval()
    inputs = torch.randn(2, 6, 8)
    changed = inputs.clone()
    changed[1] += 20
    writes: list[torch.Tensor] = []
    handle = memory.read_write[2].register_forward_hook(
        lambda _module, _args, output: writes.append(output.detach())
    )
    with torch.no_grad():
        first = memory(inputs)
        second = memory(changed)
    handle.remove()
    torch.testing.assert_close(first[0], second[0], atol=1e-6, rtol=1e-6)
    assert len(writes) == 12
    assert memory.memory_slots == 2


def test_retrieval_index_changes_fusion_output() -> None:
    torch.manual_seed(29)
    fusion = RetrievalFusion(width=8, learned=False, cross_attention=False).eval()
    for layer in fusion.fusion:
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    query = torch.randn(1, 3, 8)
    index = torch.randn(5, 8)
    with torch.no_grad():
        without_index = fusion(query, None)
        with_index = fusion(query, index)
    assert not torch.allclose(without_index, with_index)


def test_iterative_halting_is_per_sample() -> None:
    torch.manual_seed(31)
    core = IterativeCore(width=4, refinement="latent_recurrent", adaptive=True, steps=4)
    with torch.no_grad():
        core.halting.weight.zero_()
        core.halting.bias.zero_()
        core.halting.weight[0, 0] = 10
    inputs = torch.stack((torch.ones(3, 4), -torch.ones(3, 4)))
    core(inputs)
    assert core.last_sample_steps == (1, 4)


def test_moe_executes_only_selected_expert() -> None:
    torch.manual_seed(37)
    block = MoEBlock(width=8, ffn=16, experts=4, top_k=1)
    with torch.no_grad():
        block.router.weight.zero_()
        block.router.bias.copy_(torch.tensor([10.0, 0.0, 0.0, 0.0]))
    calls = [0, 0, 0, 0]
    handles = [
        expert.register_forward_hook(
            lambda _module, _args, _output, i=i: calls.__setitem__(i, calls[i] + 1)
        )
        for i, expert in enumerate(block.experts)
    ]
    output = block(torch.randn(2, 5, 8))
    for handle in handles:
        handle.remove()
    assert output.shape == (2, 5, 8)
    assert calls == [1, 0, 0, 0]

def test_dynamic_compute_skips_inactive_blocks() -> None:
    from agi_ai.architecture_modules import instantiate_candidate
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates

    candidate = next(
        item
        for item in generate_candidates()
        if item["family"] == "dynamic_compute"
        and item["factors"]["policy"] == "adaptive_depth"
    )
    compiled = next(
        item
        for item in compile_portfolio(generate_candidates())
        if item["candidate_id"] == candidate["candidate_id"]
    )
    model = instantiate_candidate(compiled).eval()
    with torch.no_grad():
        model.core["gate"].weight.zero_()
        model.core["gate"].bias.fill_(-10.0)

    calls = [0 for _ in model.core["blocks"]]
    handles = [
        block.register_forward_hook(
            lambda _module, _args, _output, i=i: calls.__setitem__(i, calls[i] + 1)
        )
        for i, block in enumerate(model.core["blocks"])
    ]
    with torch.no_grad():
        logits = model(torch.randint(0, 256, (2, 7), dtype=torch.long))
    for handle in handles:
        handle.remove()

    assert logits.shape == (2, 7, 256)
    assert model.last_executed_depth == 1
    assert calls[0] == 1
    assert all(count == 0 for count in calls[1:])
\n