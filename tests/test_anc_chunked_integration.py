import copy

import pytest
import torch

from agi_ai.anc_stable_memory import StableMemory


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("length", [7, 33, 65])
def test_chunked_integration(seed, length):
    torch.manual_seed(seed)
    a = StableMemory(12, 8, 5).double()
    b = copy.deepcopy(a)
    b.chunked_scan = True
    b.chunk_size = 16
    x = torch.randn(2, length, 12, dtype=torch.double, requires_grad=True)
    s = torch.randn(2, 8, 5, dtype=torch.double, requires_grad=True)
    xx = x.detach().clone().requires_grad_()
    ss = s.detach().clone().requires_grad_()
    y, z = a(x, s)
    yy, zz = b(xx, ss)
    torch.testing.assert_close(y, yy, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(z, zz, atol=1e-10, rtol=1e-10)
    gy, gz = torch.randn_like(y), torch.randn_like(z)
    ga = torch.autograd.grad((y, z), (x, s, *a.parameters()), (gy, gz))
    gb = torch.autograd.grad((yy, zz), (xx, ss, *b.parameters()), (gy, gz))
    for u, v in zip(ga, gb, strict=True):
        torch.testing.assert_close(u, v, atol=1e-9, rtol=1e-9)
    with torch.no_grad():
        p, st = b(xx[:, :3], ss)
        q, st = b(xx[:, 3:], st)
        torch.testing.assert_close(torch.cat((p,q),1), yy, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(st, zz, atol=1e-10, rtol=1e-10)
