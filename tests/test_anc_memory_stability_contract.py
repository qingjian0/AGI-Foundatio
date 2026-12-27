import math

import pytest
import torch

from agi_ai.anc_stable_memory import StableMemory, stable_memory_step


@pytest.mark.parametrize("seed", [17, 29, 53])
@pytest.mark.parametrize("key_dim", [4, 16, 32])
def test_homogeneous_contraction(seed, key_dim):
    g = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)
    a, c = rand(4,key_dim,8), rand(4,key_dim,8)
    k, v, b, w, d = rand(4,key_dim), rand(4,8), rand(4,1), rand(4,8), rand(4,key_dim)
    lhs = (stable_memory_step(a,k,v,b,w,d)-stable_memory_step(c,k,v,b,w,d)).norm(dim=(-2,-1))
    rhs = d.sigmoid().amax(-1)*(a-c).norm(dim=(-2,-1))
    assert torch.all(lhs <= rhs + 1e-12)

@pytest.mark.parametrize("half_life", [2., 1024., 1000000.])
def test_retention_initialization_fp64(half_life):
    m = StableMemory(16, 8, 8).double()
    m.initialize_retention(half_life, half_life)
    d = m.project.bias[16:24].sigmoid()
    expected = torch.full_like(d, -math.log(2.))
    torch.testing.assert_close(d.log()*half_life, expected, atol=1e-9, rtol=1e-9)

@pytest.mark.parametrize("backend", ["serial", "chunked", "affine"])
def test_streaming_nonzero_initial_state(backend):
    torch.manual_seed(17)
    m = StableMemory(16,8,8).double()
    m.chunked_scan = backend == "chunked"
    m.parallel_scan = backend == "affine"
    m.chunk_size = 7
    x = torch.randn(2,31,16,dtype=torch.float64)
    s = torch.randn(2,8,8,dtype=torch.float64)
    y, final = m(x,s)
    p, mid = m(x[:,:11],s)
    q, end = m(x[:,11:],mid)
    torch.testing.assert_close(y,torch.cat([p,q],1),atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(final,end,atol=1e-10,rtol=1e-10)


@pytest.mark.parametrize("seed", [17, 29, 53])
@pytest.mark.parametrize("backend", ["chunked", "affine"])
def test_state_adjoint_and_parameter_parity(seed, backend):
    torch.manual_seed(seed)
    reference = StableMemory(16, 8, 8).double()
    reference.initialize_retention(2., 1024.)
    candidate = StableMemory(16, 8, 8).double()
    candidate.load_state_dict(reference.state_dict())
    candidate.chunked_scan = backend == "chunked"
    candidate.parallel_scan = backend == "affine"
    candidate.chunk_size = 7
    x = torch.randn(2, 33, 16, dtype=torch.float64)
    s = torch.randn(2, 8, 8, dtype=torch.float64)
    dy = torch.randn_like(x)
    ds = torch.randn_like(s)
    def run(model, split):
        xx = x.clone().requires_grad_()
        ss = s.clone().requires_grad_()
        if split:
            a, mid = model(xx[:, :13], ss)
            b, end = model(xx[:, 13:], mid)
            y = torch.cat((a, b), dim=1)
        else:
            y, end = model(xx, ss)
        grads = torch.autograd.grad((y * dy).sum() + (end * ds).sum(),
                                    (xx, ss, *model.parameters()))
        return (y, end, *grads)
    expected = run(reference, False)
    actual = run(candidate, True)
    for a, b in zip(actual, expected, strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
