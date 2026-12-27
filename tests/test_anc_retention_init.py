import copy

import pytest
import torch

from agi_ai.anc_stable_memory import StableMemory


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_retention_init(seed):
    torch.manual_seed(seed)
    m = StableMemory(12,8,5).double()
    old = copy.deepcopy(m.state_dict())
    m.initialize_retention(2,1024)
    expected = torch.exp(-torch.log(torch.tensor(2.,dtype=torch.double))/torch.logspace(1,10,8,base=2,dtype=torch.double))
    torch.testing.assert_close(m.project.bias[16:24].sigmoid(),expected)
    assert torch.count_nonzero(m.project.weight[16:24]) == 0
    for name in ("weight","bias"):
        actual = getattr(m.project,name)
        torch.testing.assert_close(actual[:16],old["project."+name][:16])
        torch.testing.assert_close(actual[24:],old["project."+name][24:])
    other = copy.deepcopy(m)
    other.chunked_scan = True
    x = torch.randn(2,65,12,dtype=torch.double)
    for model in (m,other):
        y,s = model(x)
        (y.square().mean()+s.square().mean()).backward()
        if model is m:
            ref = y,s
        else:
            for a,b in zip(ref,(y,s), strict=True):
                torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-9)
    for a,b in zip(m.parameters(),other.parameters(), strict=True):
        torch.testing.assert_close(a.grad,b.grad,atol=1e-9,rtol=1e-9)

@pytest.mark.parametrize("bounds", [(0,1),(2,1),(1,float("inf"))])
def test_invalid_retention(bounds):
    with pytest.raises(ValueError):
        StableMemory(8,4,4).initialize_retention(*bounds)
