"""A posteriori grouped recurrence bounds in real arithmetic, fixed upstream gradient."""
import torch


@torch.no_grad()
def grouped_error_bounds(x, w, h0, h, g, dx):
    """Return per-batch/group state, input, weight and initial-state bounds.

    Shapes match ANC grouped scan. Weight bound is aggregated across batch
    and time. Floating point roundoff is not enclosed.
    """
    q = w.abs().sum(-1).amax(-1)
    valid = q < 1
    den = torch.where(valid, 1 - q, 1)
    prev = torch.cat((h0[:, None], h[:, :-1]), dim=1)
    f = torch.tanh(x + torch.einsum("gij,btgj->btgi", w, prev))
    eh = (f - h).abs().amax(dim=(1, 3)) / den
    nxt = torch.cat((dx[:, 1:], torch.zeros_like(dx[:, :1])), dim=1)
    a = g + torch.einsum("gji,btgj->btgi", w, nxt)
    rd = (dx - (1 - h.square()) * a).abs().sum(-1).amax(1)
    ed = (rd + 2 * eh * a.abs().sum(-1).amax(1)) / den
    valid = valid & (h.abs().amax(dim=(1, 3)) <= 1)
    valid = valid & torch.isfinite(eh) & torch.isfinite(ed)
    eh = torch.where(valid, eh, float("inf"))
    ed = torch.where(valid, ed, float("inf"))
    ep = torch.cat((torch.zeros_like(eh[:, None]), eh[:, None].expand(-1, h.size(1)-1, -1)), dim=1)
    ew = (ed[:, None] * prev.abs().amax(-1) +
          (dx.abs().sum(-1) + ed[:, None]) * ep).sum(dim=(0, 1))
    return eh, ed, ew, q * ed
