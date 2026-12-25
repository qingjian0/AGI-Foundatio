"""Finite-horizon ANC error propagation in real arithmetic.

Not a floating-point enclosure. Fixed upstream gradient.
"""
import torch

from .anc_affine_error_scan import affine_prefix_linear


@torch.no_grad()
def finite_horizon_bounds(x, w, h0, h, g, dx, *, parallel=False):
    """Return state, input, weight and initial-state error bounds.

    Uses the global Lipschitz constant per group but propagates local
    residuals instead of assuming an infinite contraction horizon.
    """
    q = w.abs().sum(-1).amax(-1)
    prev = torch.cat((h0[:, None], h[:, :-1]), dim=1)
    f = torch.tanh(x + torch.einsum("gij,btgj->btgi", w, prev))
    residual = (f-h).abs().amax(-1)
    if parallel:
        eh = affine_prefix_linear(q.expand_as(residual), residual)
    else:
        e = torch.zeros_like(residual[:, 0])
        states = []
        for r in residual.unbind(1):
            e = r + q * e
            states.append(e)
        eh = torch.stack(states, 1)
    nxt = torch.cat((dx[:, 1:], torch.zeros_like(dx[:, :1])), dim=1)
    a = g + torch.einsum("gji,btgj->btgi", w, nxt)
    rd = (dx-(1-h.square())*a).abs().sum(-1)
    local = rd + 2*eh*a.abs().sum(-1)
    if parallel:
        ed = affine_prefix_linear(q.expand_as(local), local.flip(1)).flip(1)
    else:
        e = torch.zeros_like(local[:, 0])
        reverse = []
        for r in reversed(local.unbind(1)):
            e = r + q*e
            reverse.append(e)
        ed = torch.stack(reverse[::-1], 1)
    ep = torch.cat((torch.zeros_like(eh[:, :1]), eh[:, :-1]), 1)
    ew = (ed*prev.abs().amax(-1)+(dx.abs().sum(-1)+ed)*ep).sum((0,1))
    eh0 = q*ed[:,0]
    valid = (h.abs().amax((1,3)) <= 1) & torch.isfinite(eh).all(1) & torch.isfinite(ed).all(1)
    return (torch.where(valid, eh.amax(1), float("inf")),
            torch.where(valid, ed.amax(1), float("inf")),
            torch.where(valid.all(0)&torch.isfinite(ew), ew, float("inf")),
            torch.where(valid&torch.isfinite(eh0), eh0, float("inf")))
