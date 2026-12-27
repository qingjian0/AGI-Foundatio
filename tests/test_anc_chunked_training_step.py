import copy

import pytest
import torch

from agi_ai.anc_scalable import ScalableANC


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_chunked_training_step(seed):
    torch.manual_seed(seed)
    a = ScalableANC(width=16, layers=2, group_dim=4, memory_dim=8, vocab=32).double()
    b = copy.deepcopy(a).use_memory_backend("chunked", block_size=8)
    oa = torch.optim.AdamW(a.parameters(), lr=0.001)
    ob = torch.optim.AdamW(b.parameters(), lr=0.001)
    for _ in range(3):
        ids = torch.randint(32, (2, 18))
        losses = []
        for model, opt in ((a, oa), (b, ob)):
            opt.zero_grad()
            logits, _ = model(ids[:, :-1])
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 32), ids[:, 1:].reshape(-1))
            loss.backward()
            losses.append(loss.detach())
        torch.testing.assert_close(*losses, atol=1e-10, rtol=1e-10)
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-9, rtol=1e-9)
        oa.step()
        ob.step()
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=1e-9, rtol=1e-9)
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(oa.state[p][key], ob.state[q][key], atol=1e-9, rtol=1e-9)
