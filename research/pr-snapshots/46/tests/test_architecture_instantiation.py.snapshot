from __future__ import annotations

import torch

from agi_ai.architecture_modules import instantiate_candidate
from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates


def test_all_100_candidates_match_formula_parameter_counts_and_forward() -> None:
    compiled = compile_portfolio(generate_candidates())
    assert len(compiled) == 100
    families = set()
    for item in compiled:
        model = instantiate_candidate(item)
        actual = model.trainable_parameter_count()
        expected = item["compiled_graph"]["parameter_count"]
        assert actual == expected, f'{item["candidate_id"]}: actual={actual}, formula={expected}'
        families.add(item["family"])
        logits = model(torch.randint(0,256,(2,8),dtype=torch.long))
        assert logits.shape == (2,8,256)
        assert torch.isfinite(logits).all()
        logits.float().square().mean().backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad]
        assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert len(families) == 10

def test_memory_slots_are_runtime_buffers_not_trainable_parameters() -> None:
    compiled = compile_portfolio(generate_candidates())
    for item in compiled:
        if item["family"] in {"episodic_memory","hierarchical_memory"}:
            model = instantiate_candidate(item)
            assert model.external_memory.shape[0] > 0
            assert "external_memory" not in dict(model.named_parameters())
