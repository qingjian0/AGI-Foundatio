"""Channelwise decay and delta-write causal mixer."""
import torch
from torch import nn
from torch.nn import functional as F


class ANCMixer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.n_heads
        self.dim = config.hidden_size // self.heads
        self.qkvabw = nn.Linear(config.hidden_size, 6 * config.hidden_size,
                                bias=config.linear_bias)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size,
                              bias=config.linear_bias)

    def stream(self, x, state=None):
        batch, length, width = x.shape
        q, k, v, a, b, w = [
            z.reshape(batch, length, self.heads, self.dim).float()
            for z in self.qkvabw(x).chunk(6, dim=-1)
        ]
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        a, b, w = a.sigmoid(), b.sigmoid(), w.sigmoid()
        if state is None:
            state = q.new_zeros(batch, self.heads, self.dim, self.dim)
        outputs = []
        for t in range(length):
            kt = k[:, t]
            z = a[:, t, :, :, None] * state
            erase = ((b[:, t] * kt).unsqueeze(-2) @ z)
            state = z + kt.unsqueeze(-1) * (
                (w[:, t] * v[:, t]).unsqueeze(-2) - erase)
            outputs.append((q[:, t].unsqueeze(-2) @ state).squeeze(-2))
        y = torch.stack(outputs, dim=1).reshape(batch, length, width)
        return self.proj(y.to(x.dtype)), state

    def forward(self, x):
        return self.stream(x)[0]
