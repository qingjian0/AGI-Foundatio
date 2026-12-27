"""Finite horizon certificate regression against exact autograd."""
import pytest
import torch

from agi_ai.anc_channel_bounds import channel_bounds
from agi_ai.anc_error_bounds import grouped_error_bounds
from agi_ai.anc_finite_horizon_bounds import finite_horizon_bounds
from agi_ai.anc_local_state_bounds import local_bidirectional_bounds


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("seed", [17, 29, 43])
@pytest.mark.parametrize("scale", [0.2, 0.8, 0.98, 1.1])
def test_finite_horizon_exact(seed, scale, parallel):
    rng = torch.Generator().manual_seed(seed)
    w = torch.randn(2, 4, 4, generator=rng, dtype=torch.float64)
    w = (scale*w/w.abs().sum(-1).amax(-1)[:, None, None]).requires_grad_()
    x = torch.randn(2, 17, 2, 4, generator=rng, dtype=torch.float64).requires_grad_()
    h0 = torch.randn(2, 2, 4, generator=rng, dtype=torch.float64).requires_grad_()
    states = []
    p = h0
    for xt in x.unbind(1):
        p = torch.tanh(xt + torch.einsum("gij,bgj->bgi", w, p))
        states.append(p)
    exact = torch.stack(states, 1)
    g = torch.randn(exact.shape, generator=rng, dtype=torch.float64)
    dx, dw, dh0 = torch.autograd.grad((exact*g).sum(), (x,w,h0))
    h = (exact.detach()+0.001).clamp(-1,1)
    d = dx+0.001
    bounds = finite_horizon_bounds(x,w,h0,h,g,d,parallel=parallel)
    for new, serial in zip(bounds, finite_horizon_bounds(x,w,h0,h,g,d), strict=True):
        torch.testing.assert_close(new, serial, rtol=1e-12, atol=1e-12)
    prev = torch.cat((h0[:,None],h[:,:-1]),1)
    errors = ((exact-h).abs().amax((1,3)),
              (dx-d).abs().sum(-1).amax(1),
              (dw-torch.einsum("btgi,btgj->gij",d,prev)).abs().amax((1,2)),
              (dh0-torch.einsum("gji,bgj->bgi",w,d[:,0])).abs().sum(-1))
    local = local_bidirectional_bounds(x,w,h0,h,g,d)
    ratios = [(new / old.clamp_min(1e-300)).amax().item() for new,old in zip(local,bounds, strict=True)]
    print(f'local/global worst ratios seed={seed} scale={scale} parallel={parallel}: {ratios}')
    for error,bound,global_bound in zip(errors,local,bounds, strict=True):
        assert torch.isfinite(bound).all()
        assert (error <= bound+1e-12).all()
        assert (bound <= global_bound+1e-12).all()
    raw = channel_bounds(x,w,h0,h,g,d,intersect=False,parallel=parallel)
    for actual,reference in zip(raw,channel_bounds(x,w,h0,h,g,d,intersect=False), strict=True):
        torch.testing.assert_close(actual,reference,rtol=1e-12,atol=1e-12)
    for error,bound in zip(errors,raw, strict=True):
        assert torch.isfinite(bound).all()
        assert (error <= bound+1e-12).all()
    print('raw channel/local ratios:', [(a/b.clamp_min(1e-300)).amax().item() for a,b in zip(raw,local, strict=True)])
    forward = channel_bounds(x,w,h0,h,g,d,intersect=False,parallel=parallel,forward_parallel=True)
    for error,bound in zip(errors,forward, strict=True):
        assert torch.isfinite(bound).all()
        assert (error <= bound+1e-12).all()
    print('forward parallel/global ratios:', [(a/b.clamp_min(1e-300)).amax().item() for a,b in zip(forward,bounds, strict=True)])
    channel = channel_bounds(x,w,h0,h,g,d,parallel=parallel,forward_parallel=True)
    print('channel/global worst ratios:', [(a/b.clamp_min(1e-300)).amax().item() for a,b in zip(channel,bounds, strict=True)])
    for error,bound,old in zip(errors,channel,local, strict=True):
        assert torch.isfinite(bound).all()
        assert (error <= bound+1e-12).all()
        assert (bound <= old+1e-12).all()
    for error,bound in zip(errors,bounds, strict=True):
        assert torch.isfinite(bound).all()
        assert (error <= bound+1e-12).all()
    if scale < 1:
        for new,old in zip(bounds,grouped_error_bounds(x,w,h0,h,g,d), strict=True):
            assert (new <= old+1e-12).all()
