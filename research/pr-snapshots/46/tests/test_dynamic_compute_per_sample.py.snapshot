from __future__ import annotations

import torch
from torch import nn

from agi_ai.architecture_modules import instantiate_candidate
from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates


def test_adaptive_dynamic_compute_tracks_distinct_per_sample_depths() -> None:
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
    blocks = model.core["blocks"]
    blocks[0] = nn.Identity()
    for index in range(1, len(blocks)):
        blocks[index] = nn.Identity()

    with torch.no_grad():
        model.embedding.weight.zero_()
        model.embedding.weight[1, 0] = 1.0
        model.embedding.weight[2, 0] = -1.0
        model.core["gate"].weight.zero_()
        model.core["gate"].weight[0, 0] = 10.0
        model.core["gate"].bias.zero_()

    calls = [0 for _ in blocks]
    handles = [
        block.register_forward_hook(
            lambda _module, _args, _output, index=index: calls.__setitem__(
                index, calls[index] + 1
            )
        )
        for index, block in enumerate(blocks)
    ]
    with torch.no_grad():
        logits = model(torch.tensor([[1, 1, 1], [2, 2, 2]], dtype=torch.long))
    for handle in handles:
        handle.remove()

    assert logits.shape == (2, 3, 256)
    assert model.last_sample_depths == (len(blocks), 1)
    assert calls[0] == 1
    assert all(count == 1 for count in calls[1:])
