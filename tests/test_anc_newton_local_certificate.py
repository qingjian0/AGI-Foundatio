import pytest
import torch
from agi_ai.anc_omega import newton_states, grouped_tanh_scan

@pytest.mark.parametrize("seed", [17, 29, 43])
def test_saturated_noncontractive_local_acceptance(seed):
    rng = torch.Generator().manual_seed(seed)
    x = 8 + torch.rand(2, 17, 2, 4, generator=rng, dtype=torch.float64)
    w = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1) * 1.1
    h0 = torch.zeros_like(x[:, 0])
    exact, _ = grouped_tanh_scan(x, w, h0)
    old, old_ok = newton_states(x, w, h0)
    new, new_ok = newton_states(x, w, h0, local_certificate=True)
    assert not old_ok
    assert new_ok
    torch.testing.assert_close(old, exact, rtol=0, atol=0)
    torch.testing.assert_close(new, exact, rtol=0, atol=1e-11)

def test_zero_budget_exact_fallback():
    x = torch.randn(2, 17, 2, 4, dtype=torch.float64)
    w = torch.eye(4, dtype=x.dtype).repeat(2, 1, 1)
    h0 = torch.zeros_like(x[:, 0])
    actual, ok = newton_states(x, w, h0, budget=0, local_certificate=True)
    assert not ok
    torch.testing.assert_close(actual, grouped_tanh_scan(x,w,h0)[0], rtol=0, atol=0)

from agi_ai.anc_omega import tree_adjoint_scan

@pytest.mark.parametrize("seed", [17, 29, 43])
@pytest.mark.parametrize("scale", [0.8, 1.1])
@pytest.mark.parametrize("serial", [False, True])
def test_certified_vjp(seed, scale, serial):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 17, 2, 4, generator=rng, dtype=torch.float64)
    w = torch.randn(2, 4, 4, generator=rng, dtype=x.dtype)
    w = w / w.abs().sum(-1, keepdim=True) * scale
    h0 = torch.randn(2, 2, 4, generator=rng, dtype=x.dtype)
    g = torch.randn(x.shape, generator=rng, dtype=x.dtype)
    inputs = tuple(v.requires_grad_() for v in (x,w,h0))
    ref, last = grouped_tanh_scan(*inputs)
    expected = torch.autograd.grad((ref*g).sum()+last.sum(), inputs)
    actual, last = tree_adjoint_scan(*inputs, newton=True, certified=True, serial_backward=serial)
    grads = torch.autograd.grad((actual*g).sum()+last.sum(), inputs)
    torch.testing.assert_close(actual, ref, rtol=0, atol=1e-11)
    for a,b in zip(grads,expected):
        torch.testing.assert_close(a,b,rtol=0,atol=1e-11)
