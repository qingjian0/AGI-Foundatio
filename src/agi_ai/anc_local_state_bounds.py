"""Local state error refinement in real arithmetic, not rounding-certified."""
import torch

from .anc_affine_error_scan import affine_prefix_linear


@torch.no_grad()
def _state_geometry(x, w, h0, h, refinements=2, *, geometry=None):
    if refinements < 0:
        raise ValueError("refinements must be nonnegative")
    if geometry is None:
        prev = torch.cat((h0[:, None], h[:, :-1]), 1)
        z = x + torch.einsum("gij,btgj->btgi", w, prev)
        row = w.abs().sum(-1)
        residual = (z.tanh()-h).abs().amax(-1)
    else:
        prev, z, row, residual = geometry
    q = row.amax(-1).expand_as(residual)
    e = affine_prefix_linear(q, residual)
    for _ in range(refinements):
        ep = torch.cat((torch.zeros_like(e[:, :1]), e[:, :-1]), 1)
        radius = ep[..., None]*row
        nearest = (z.abs()-radius).clamp_min(0)
        slope = 1-nearest.tanh().square()
        local_q = (slope*row).amax(-1)
        e = torch.minimum(e, affine_prefix_linear(local_q, residual))
    valid = torch.isfinite(e).all(1) & (h.abs().amax((1,3)) <= 1)
    return torch.where(valid[:, None], e, float("inf")), prev, z, row


@torch.no_grad()
def local_state_bounds(x, w, h0, h, refinements=2):
    return _state_geometry(x, w, h0, h, refinements)[0]


@torch.no_grad()
def local_bidirectional_bounds(x, w, h0, h, g, dx, refinements=2):
    eh, prev, z, row = _state_geometry(x,w,h0,h,refinements)
    nxt = torch.cat((dx[:,1:],torch.zeros_like(dx[:,:1])),1)
    a = g + torch.einsum("gji,btgj->btgi",w,nxt)
    rd = (dx-(1-h.square())*a).abs().sum(-1)
    ep = torch.cat((torch.zeros_like(eh[:,:1]),eh[:,:-1]),1)
    slope = 1-(z.abs()-ep[...,None]*row).clamp_min(0).tanh().square()
    # Induced L1 norm of diag(slope) W.T: maximum column sum.
    q = torch.einsum("btgi,gji->btgj",slope,w.abs()).amax(-1)
    local = rd+2*eh*a.abs().sum(-1)
    ed = affine_prefix_linear(q.flip(1),local.flip(1)).flip(1)
    ew = (ed*prev.abs().amax(-1)+(dx.abs().sum(-1)+ed)*ep).sum((0,1))
    eh0 = row.amax(-1)*ed[:,0]
    valid = torch.isfinite(eh).all(1)&torch.isfinite(ed).all(1)
    return (torch.where(valid,eh.amax(1),float("inf")),
            torch.where(valid,ed.amax(1),float("inf")),
            torch.where(valid.all(0)&torch.isfinite(ew),ew,float("inf")),
            torch.where(valid&torch.isfinite(eh0),eh0,float("inf")))
