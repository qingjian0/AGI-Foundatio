"""Genesis-0: trainable recurrent evidence model with optional local memory.
Not a language model or a demonstrated AGI. Feedback is applied after prediction.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Genesis(nn.Module):
    def __init__(self, input_dim=4, width=32, memory_dim=16, local=True, nonlinear=False, hybrid=False):
        super().__init__()
        self.cell = nn.GRUCell(input_dim + 2, width)
        self.key = nn.Linear(input_dim, memory_dim, bias=False)
        self.nonlinear = nonlinear
        if nonlinear:
            self.key = nn.Sequential(
                nn.Linear(input_dim, memory_dim), nn.SiLU(),
                nn.Linear(memory_dim, memory_dim, bias=False),
            )
        self.hybrid = hybrid
        if hybrid:
            self.direct_key = nn.Linear(input_dim, memory_dim, bias=False)
            self.mix = nn.Linear(width + input_dim, 1)
        self.head = nn.Linear(width + input_dim, 1)
        self.gate = nn.Parameter(torch.tensor(0.0))
        self.width, self.memory_dim, self.local = width, memory_dim, local

    def forward(self, x, feedback, observed, state=None):
        """x [B,T,D], feedback/observed [B,T,1]; output [B,T,1].
        Unobserved feedback is ignored. State is explicit and differentiable.
        """
        b, t, _ = x.shape
        if state is None:
            h = x.new_zeros(b, self.width)
            m = x.new_zeros(b, self.memory_dim)
        else:
            h, m = state
        rows = []
        for i in range(t):
            q = x[:, i]
            k = F.normalize(self.key(q), dim=-1)
            if self.hybrid:
                a = self.mix(torch.cat((h, q), -1)).sigmoid()
                direct = F.normalize(self.direct_key(q), dim=-1)
                k = F.normalize(a * k + (1 - a) * direct, dim=-1)
            read = (m * k).sum(-1, keepdim=True)
            pred = self.head(torch.cat((h, q), -1))
            if self.local:
                pred = pred + read
            rows.append(pred)
            mask = observed[:, i].bool()
            y = torch.where(mask, feedback[:, i], torch.zeros_like(pred))
            if self.local:
                delta = torch.where(mask, y - pred, torch.zeros_like(pred))
                m = m + self.gate.sigmoid() * k * delta
            h = self.cell(torch.cat((q, y, mask.to(q.dtype)), -1), h)
        return (torch.stack(rows, 1) if rows else x.new_empty(b, 0, 1)), (h, m)
