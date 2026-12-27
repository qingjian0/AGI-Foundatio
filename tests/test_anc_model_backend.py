import copy

import pytest
import torch

from agi_ai.anc_scalable import ScalableANC


@pytest.mark.parametrize("backend", ["affine", "chunked"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_model_backend(backend, seed):
    torch.manual_seed(seed)
    a = ScalableANC(width=16, layers=2, group_dim=4, memory_dim=8, vocab=32).double()
    b = copy.deepcopy(a).use_memory_backend(backend, block_size=8)
    ids = torch.randint(32, (2, 19))
    target = torch.randint(32, (2, 19))
    for model in (a,b):
        logits, state = model(ids)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), target.flatten())
        loss.backward()
        if model is a:
            ref = logits.detach()
            refstate = state
        else:
            torch.testing.assert_close(logits, ref, atol=1e-9, rtol=1e-9)
            for pair, expected in zip(state, refstate, strict=True):
                for x,y in zip(pair, expected, strict=True):
                    torch.testing.assert_close(x,y,atol=1e-9,rtol=1e-9)
    for p,q in zip(a.parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(p.grad,q.grad,atol=1e-8,rtol=1e-8)
    with torch.no_grad():
        x,s=b(ids[:,:5])
        y,s=b(ids[:,5:],s)
        torch.testing.assert_close(torch.cat((x,y),1),ref,atol=1e-9,rtol=1e-9)
