"""Opt-in adaptive discounted ridge reference. FP64 state, serial solve."""
import math

import torch
import torch.nn.functional as F
from torch import nn


def discounted_ridge_step(a, b, k, u, weight, decay, alpha):
    """A,B are sufficient statistics; k is normalized, weight is in [0,1].

    For valid initialization A >= alpha I is invariant. This is a
    study-oriented reference recurrence, not a fused or parallel kernel.
    """
    eye = torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
    decay = decay[..., None]
    weight = weight[..., None]
    a = decay * a + (1 - decay) * alpha * eye + weight * (k[..., :, None] * k[..., None, :])
    b = decay * b + weight * k[..., :, None] * u[..., None, :]
    return a, b


class AdaptiveRidgeMemory(nn.Module):
    """Opt-in bounded-forgetting ridge memory with FP64 sufficient statistics.

    The learned forgetting gate reuses the StableMemory projection layout,
    so the parameter count matches. fixed_decay=True is the matched fixed-gate
    control. State is (regularized Gram matrix, cross-covariance).
    """

    def __init__(self, width, k, v, decay=0.98, alpha=0.1,
                 min_decay=0.9, max_decay=0.9999, fixed_decay=False):
        super().__init__()
        if (min(width, k, v) < 1 or not math.isfinite(alpha) or alpha <= 0
                or not 0 < min_decay < decay < max_decay < 1):
            raise ValueError("invalid adaptive ridge configuration")
        self.k, self.v, self.alpha = k, v, alpha
        self.decay, self.min_decay, self.max_decay = decay, min_decay, max_decay
        self.fixed_decay = fixed_decay
        self.project = nn.Linear(width, 3 * k + 2 * v + 1)
        self.output = nn.Linear(v, width, bias=False)

        # Initialize the learned gate to exactly the fixed-decay control.
        p = (decay - min_decay) / (max_decay - min_decay)
        with torch.no_grad():
            self.project.weight[2 * k:3 * k].zero_()
            self.project.bias[2 * k:3 * k].fill_(math.log(p / (1 - p)))

    def forward(self, x, state=None):
        if x.ndim != 3:
            raise ValueError("expected batch-major [batch,time,width]")
        batch = x.shape[0]
        if state is None:
            a = self.alpha * torch.eye(
                self.k, device=x.device, dtype=torch.float64
            ).expand(batch, -1, -1)
            b = torch.zeros(batch, self.k, self.v, device=x.device, dtype=torch.float64)
        else:
            if not isinstance(state, tuple) or len(state) != 2:
                raise ValueError("expected (Gram, cross-covariance) state")
            a, b = state
            if (a.shape != (batch, self.k, self.k)
                    or b.shape != (batch, self.k, self.v)
                    or a.dtype != torch.float64 or b.dtype != torch.float64
                    or a.device != x.device or b.device != x.device
                    or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
                raise ValueError("incompatible adaptive ridge state")
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite input")
        if x.shape[1] == 0:
            return x, (a, b)

        k, q, d, v, w, g = self.project(x).double().split(
            (self.k, self.k, self.k, self.v, self.v, 1), dim=-1
        )
        k, q = F.normalize(k, dim=-1), F.normalize(q, dim=-1)
        u, weight = w.sigmoid() * v, g.sigmoid()
        if self.fixed_decay:
            decay = torch.full_like(weight, self.decay)
        else:
            decay = self.min_decay + (
                self.max_decay - self.min_decay
            ) * d.mean(-1, keepdim=True).sigmoid()

        reads = []
        for kt, qt, ut, wt, dt in zip(
            k.unbind(1), q.unbind(1), u.unbind(1),
            weight.unbind(1), decay.unbind(1), strict=True
        ):
            a, b = discounted_ridge_step(a, b, kt, ut, wt, dt, self.alpha)
            factor = torch.linalg.cholesky(a)
            solved = torch.cholesky_solve(b, factor)
            reads.append((qt.unsqueeze(1) @ solved).squeeze(1))
        return self.output(torch.stack(reads, 1).to(x.dtype)), (a, b)
