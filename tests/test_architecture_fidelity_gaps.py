from __future__ import annotations

import torch

from agi_ai.architecture_modules import instantiate_candidate
from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates


def _candidate(family: str):
    rows = compile_portfolio(generate_candidates())
    return next(row for row in rows if row["family"] == family)


def test_all_100_candidates_match_formula_parameter_counts_and_forward() -> None:
    rows = compile_portfolio(generate_candidates())
    assert len(rows) == 100
    for item in rows:
        model = instantiate_candidate(item)
        assert model.trainable_parameter_count() == item["compiled_graph"]["parameter_count"]
        logits = model(torch.randint(0, 256, (2, 8), dtype=torch.long))
        assert logits.shape == (2, 8, 256)
        assert torch.isfinite(logits).all()
        logits.float().square().mean().backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad]
        assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients)


def test_moe_executes_only_selected_experts() -> None:
    model = instantiate_candidate(_candidate("mixture_of_experts"))
    with torch.no_grad():
        model.core.router.weight.zero_()
        model.core.router.bias.fill_(-10)
        model.core.router.bias[0] = 10
    calls = []
    handles = [
        expert.register_forward_hook(
            lambda _module, _inputs, _output, expert_id=expert_id: calls.append(expert_id)
        )
        for expert_id, expert in enumerate(model.core.experts)
    ]
    input_ids = torch.randint(0, 256, (2, 8), dtype=torch.long)
    with torch.no_grad():
        hidden = model.input_norm(model.embedding(input_ids)).reshape(-1, model.width)
        expected = set(
            model.core.router(hidden).topk(model.core.top_k, dim=-1).indices.reshape(-1).tolist()
        )
    model(input_ids)
    for handle in handles:
        handle.remove()
    if model.core.balance == "expert_choice":
        assert set(calls) == set(range(len(model.core.experts)))
        assert len(calls) == len(model.core.experts)
        assert sum(model.core.last_expert_loads) > 0
    else:
        assert set(calls) == expected
        assert len(calls) == len(expected)


def test_dynamic_compute_can_exit_after_minimum_depth() -> None:
    item = _candidate("dynamic_compute")
    model = instantiate_candidate(item)
    with torch.no_grad():
        model.core["gate"].weight.zero_()
        model.core["gate"].bias.fill_(-10)
    calls = []
    handles = [block.register_forward_hook(lambda *_args: calls.append(1)) for block in model.core["blocks"]]
    model(torch.randint(0, 256, (2, 8), dtype=torch.long))
    for handle in handles:
        handle.remove()
    assert model.last_executed_depth == 1
    assert len(calls) == 1


def test_memory_candidates_read_and_write_per_example_runtime_memory() -> None:
    item = _candidate("episodic_memory")
    model = instantiate_candidate(item)
    model.eval()
    input_ids = torch.randint(0, 256, (2, 12), dtype=torch.long)
    output = model(input_ids)
    repeated = model(input_ids)
    assert torch.allclose(output, repeated)
    assert output.shape == (2, 12, 256)
    assert model.external_memory.shape[0] > 0


def test_retrieval_candidate_consumes_supplied_topk_index() -> None:
    item = _candidate("retrieval_augmented")
    model = instantiate_candidate(item)
    input_ids = torch.randint(0, 256, (2, 8), dtype=torch.long)
    baseline = model(input_ids)
    index = torch.randn(7, model.width)
    model.set_retrieval_index(index)
    retrieved = model(input_ids)
    assert retrieved.shape == baseline.shape
    assert not torch.allclose(retrieved, baseline)
    assert model.retrieval_index.shape == (7, model.width)


def test_retrieval_index_rejects_wrong_width() -> None:
    model = instantiate_candidate(_candidate("retrieval_augmented"))
    try:
        model.set_retrieval_index(torch.randn(3, model.width + 1))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid retrieval index width was accepted")


def test_transformer_rope_and_local_attention_are_active() -> None:
    item = _candidate("transformer")
    model = instantiate_candidate(item)
    block = model.core[0]
    assert block.position == item["factors"]["position"]
    assert block.attention == item["factors"]["attention"]
    ids = torch.randint(0, 256, (2, 12), dtype=torch.long)
    logits = model(ids)
    assert logits.shape == (2, 12, 256)
    assert torch.isfinite(logits).all()


def test_state_space_executes_causal_recurrent_scan() -> None:
    item = _candidate("state_space")
    model = instantiate_candidate(item)
    block = model.core[0]
    ids_a = torch.randint(0, 256, (1, 8), dtype=torch.long)
    ids_b = ids_a.clone()
    ids_b[:, -1] = (ids_b[:, -1] + 1) % 256
    with torch.no_grad():
        out_a = model(ids_a)
        out_b = model(ids_b)
    assert torch.allclose(out_a[:, :-1], out_b[:, :-1], atol=1e-6)
    assert block.last_scan_steps == 8


def test_iterative_reasoning_adaptive_halting_stops_early() -> None:
    item = next(
        row for row in compile_portfolio(generate_candidates())
        if row["family"] == "iterative_reasoning" and row["factors"]["halting"] == "adaptive"
    )
    model = instantiate_candidate(item)
    with torch.no_grad():
        model.core.halting.weight.zero_()
        model.core.halting.bias.fill_(10)
    model(torch.randint(0, 256, (2, 8), dtype=torch.long))
    assert model.core.last_executed_steps == 1
    assert model.core.last_sample_steps == (1, 1)
