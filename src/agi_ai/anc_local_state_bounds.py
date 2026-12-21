"""Local state error refinement in real arithmetic, not rounding-certified."""
import torch
from .anc_affine_error_scan import affine_prefix_linear


@torch.no_grad()
def local_state_bounds(x, w, h0, h, refinements=2):
    if refinements < 0:
        raise ValueError("refinements must be nonnegative")
    prev = torch.cat((h0[:, None], h[:, :-1]), 1)
    z = x + torch.einsum("gij,btgj->btgi", w, prev)
    row = w.abs().sum(-1)
    residual = (z.tanh()-h).abs().amax(-1)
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
    return torch.where(valid[:, None], e, float("inf"))
