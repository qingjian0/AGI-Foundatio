"""A posteriori grouped recurrence bounds in real arithmetic, fixed upstream gradient."""
import torch


@torch.no_grad()
def grouped_error_bounds(x, w, h0, h, g, dx):
    """Return per-batch/group state, input, weight and initial-state bounds.

    Shapes match ANC grouped scan. Weight bound is aggregated across batch
    and time. Floating point roundoff is not enclosed. The forward-state
    contraction uses the maximum row sum of W; the reverse adjoint uses the
    induced L1 norm of W.T (equivalently, the maximum row sum of W).
    """
    abs_w = w.abs()
    q_state = abs_w.sum(-1).amax(-1)
    q_adjoint = q_state  # ||W.T||_1 = ||W||_inf
    valid_state = q_state < 1
    valid_adjoint = q_adjoint < 1
    den_state = torch.where(valid_state, 1 - q_state, 1)
    den_adjoint = torch.where(valid_adjoint, 1 - q_adjoint, 1)
    prev = torch.cat((h0[:, None], h[:, :-1]), dim=1)
    f = torch.tanh(x + torch.einsum("gij,btgj->btgi", w, prev))
    eh = (f - h).abs().amax(dim=(1, 3)) / den_state
    valid_h = valid_state & (h.abs().amax(dim=(1, 3)) <= 1) & torch.isfinite(eh)
    eh = torch.where(valid_h, eh, float("inf"))
    nxt = torch.cat((dx[:, 1:], torch.zeros_like(dx[:, :1])), dim=1)
    a = g + torch.einsum("gji,btgj->btgi", w, nxt)
    rd = (dx - (1 - h.square()) * a).abs().sum(-1).amax(1)
    ed = (rd + 2 * eh * a.abs().sum(-1).amax(1)) / den_adjoint
    valid_d = valid_h & valid_adjoint & torch.isfinite(ed)
    ed = torch.where(valid_d, ed, float("inf"))
    ep = torch.cat((torch.zeros_like(eh[:, None]), eh[:, None].expand(-1, h.size(1)-1, -1)), dim=1)
    ew = (ed[:, None] * prev.abs().amax(-1) +
          (dx.abs().sum(-1) + ed[:, None]) * ep).sum(dim=(0, 1))
    # Invalid certificates must fail closed, including zero times infinity.
    ew = torch.where(valid_d.all(dim=0) & torch.isfinite(ew), ew, float("inf"))
    eh0 = q_adjoint * ed
    eh0 = torch.where(valid_d & torch.isfinite(eh0), eh0, float("inf"))
    return eh, ed, ew, eh0
