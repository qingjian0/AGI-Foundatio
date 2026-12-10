from __future__ import annotations

import torch

from agi_ai.architecture_modules import instantiate_candidate
from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates


def _candidate(family: str):
    rows = compile_portfolio(generate_candidates())
    return next(row for row in rows if row["family"] == family)


def test_external_memory_buffer_is_not_written_by_forward() -> None:
    model = instantiate_candidate(_candidate("episodic_memory"))
    before = model.external_memory.clone()
    model(torch.randint(0, 256, (2, 8), dtype=torch.long))
    assert torch.equal(model.external_memory, before)


def test_retrieval_index_is_not_consumed_by_forward() -> None:
    model = instantiate_candidate(_candidate("retrieval_augmented"))
    tokens = torch.randint(0, 256, (2, 8), dtype=torch.long)
    with torch.no_grad():
        baseline = model(tokens)
        model.retrieval_index = torch.randn(5, model.width)
        with_index = model(tokens)
    assert model.retrieval_index.numel() > 0
    assert torch.equal(baseline, with_index)


def test_dynamic_compute_executes_every_declared_block() -> None:
    item = _candidate("dynamic_compute")
    model = instantiate_candidate(item)
    calls = []
    handles = [
        block.register_forward_hook(lambda *_args: calls.append(1))
        for block in model.core["blocks"]
    ]
    model(torch.randint(0, 256, (2, 8), dtype=torch.long))
    for handle in handles:
        handle.remove()
    assert len(calls) == len(model.core["blocks"]) == item["compiled_graph"]["depth"]


def test_moe_executes_every_expert_before_topk_gather() -> None:
    model = instantiate_candidate(_candidate("mixture_of_experts"))
    calls = []
    handles = [
        expert.register_forward_hook(lambda *_args: calls.append(1))
        for expert in model.core.experts
    ]
    model(torch.randint(0, 256, (2, 8), dtype=torch.long))
    for handle in handles:
        handle.remove()
    assert len(calls) == len(model.core.experts)
