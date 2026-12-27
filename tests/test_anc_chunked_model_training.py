import copy

import pytest
import torch

from agi_ai.anc_scalable import ScalableANC


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_full_model_training_parity(seed):
    torch.manual_seed(seed)
    a = ScalableANC(width=16, layers=2, group_dim=4, memory_dim=8, vocab=32).double()
    b = copy.deepcopy(a).use_memory_backend("chunked", block_size=8)
    oa = torch.optim.AdamW(a.parameters(), lr=1e-3)
    ob = torch.optim.AdamW(b.parameters(), lr=1e-3)
    for _ in range(3):
        ids = torch.randint(32, (2, 20))
        for model, opt in ((a, oa), (b, ob)):
            opt.zero_grad()
            logits, _ = model(ids[:, :-1])
            loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), ids[:,1:].reshape(-1))
            loss.backward()
            opt.step()
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=1e-9, rtol=1e-8)
            torch.testing.assert_close(p.grad, q.grad, atol=1e-9, rtol=1e-8)
    with torch.no_grad():
        y, s = a(ids)
        z, t = b(ids)
        torch.testing.assert_close(y, z, atol=1e-9, rtol=1e-8)
        u, st = b(ids[:, :7])
        v, st = b(ids[:, 7:], st)
        torch.testing.assert_close(torch.cat((u,v),1), z, atol=1e-9, rtol=1e-8)
        for layer_a, layer_b, layer_c in zip(s,t,st, strict=True):
            for x, y, z in zip(layer_a,layer_b,layer_c, strict=True):
                torch.testing.assert_close(x,y,atol=1e-9,rtol=1e-8)
                torch.testing.assert_close(y,z,atol=1e-9,rtol=1e-8)
