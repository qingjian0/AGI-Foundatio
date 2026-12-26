"""Channelwise decay and delta-write causal mixer."""
import torch
from torch import nn
from torch.nn import functional as F


class UnitLowerSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, L, R):
        Z = torch.linalg.solve_triangular(L, R, upper=False, unitriangular=True)
        ctx.save_for_backward(L, Z)
        return Z

    @staticmethod
    def backward(ctx, grad):
        L, Z = ctx.saved_tensors
        W = torch.linalg.solve_triangular(L.mT, grad, upper=True, unitriangular=True)
        return -(W @ Z.mT).tril(-1), W


def chunk_scan(q, k, v, a, b, w, state):
    # Inputs: [batch, heads, time, width].
    n = q.shape[-2]
    idx = torch.arange(n, device=a.device)
    after = idx[:, None] > idx[None, :]
    P = torch.where(after[..., None], a.unsqueeze(-2), 1).cumprod(-3)
    A = a.cumprod(-2)
    e = b * k
    eye = torch.eye(n, device=q.device, dtype=q.dtype)
    L = eye + torch.einsum("...id,...ijd,...jd->...ij", e, P, k).tril(-1)
    V = w * v
    E = (e * A) @ state
    # L = I + M: V - solve(L, E + M @ V) = solve(L, V - E).
    U = UnitLowerSolve.apply(L, V - E)
    y = (q * A) @ state
    y = y + torch.einsum("...id,...ijd,...jd->...ij", q, P, k).tril() @ U
    end = A[..., -1, :, None] * state
    end = end + (P[..., -1, :, :] * k).mT @ U
    return y, end


class ANCMixer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.chunk_size = config.anc_chunk_size
        self.heads = config.n_heads
        self.dim = config.hidden_size // self.heads
        self.qkvabw = nn.Linear(config.hidden_size, 6 * config.hidden_size,
                                bias=config.linear_bias)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size,
                              bias=config.linear_bias)

    def stream(self, x, state=None, *, chunk_size=0):
        batch, length, width = x.shape
        q, k, v, a, b, w = [
            z.reshape(batch, length, self.heads, self.dim).float()
            for z in self.qkvabw(x).chunk(6, dim=-1)
        ]
        with torch.autocast(device_type=x.device.type, enabled=False):
            y, state = self._scan(q, k, v, a, b, w, state, chunk_size)
        return self.proj(y.to(x.dtype)), state

    def _scan(self, q, k, v, a, b, w, state, chunk_size):
        batch, length = q.shape[:2]
        width = self.heads * self.dim
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        a, b, w = a.sigmoid(), b.sigmoid(), w.sigmoid()
        if state is None:
            state = q.new_zeros(batch, self.heads, self.dim, self.dim)
        if chunk_size > 0:
            outputs = []
            for chunk in zip(*(z.transpose(1, 2).split(chunk_size, dim=-2)
                               for z in (q, k, v, a, b, w)), strict=True):
                y, state = chunk_scan(*chunk, state)
                outputs.append(y.transpose(1, 2))
            y = torch.cat(outputs, dim=1).reshape(batch, length, width)
            return y, state
        outputs = []
        for t in range(length):
            kt = k[:, t]
            z = a[:, t, :, :, None] * state
            erase = ((b[:, t] * kt).unsqueeze(-2) @ z)
            state = z + kt.unsqueeze(-1) * (
                (w[:, t] * v[:, t]).unsqueeze(-2) - erase)
            outputs.append((q[:, t].unsqueeze(-2) @ state).squeeze(-2))
        y = torch.stack(outputs, dim=1).reshape(batch, length, width)
        return y, state

    def forward(self, x):
        return self.stream(x, chunk_size=self.chunk_size)[0]
