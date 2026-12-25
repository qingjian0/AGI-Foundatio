"""Reference ANC memory candidate; not a fused training kernel."""
import math

import torch
import torch.nn.functional as F

from .anc_chunked_memory import chunked_memory_scan
from .anc_rls_memory import diagonal_ridge_chunk, diagonal_ridge_scan, rls_scan


def stable_memory_step(state, key, value, erase, write, decay):
    """Symmetric rank-one erase, bounded decay, independent value write.

    State [..., K, V], key [..., K], value/write [..., V].
    Erase [..., 1], decay [..., K], gates supplied as logits.
    The homogeneous map is nonexpansive in Frobenius norm in real arithmetic.
    """
    k = F.normalize(key, dim=-1)
    a = decay.sigmoid()
    b = erase.sigmoid()
    s = state * a.unsqueeze(-1)
    read = torch.einsum("...k,...kv->...v", k, s)
    residual = write.sigmoid() * value - b * read
    return s + k.unsqueeze(-1) * residual.unsqueeze(-2)


class StableMemory(torch.nn.Module):
    """Causal reference memory layer with explicit streaming state."""

    def __init__(self, width, key_dim, value_dim):
        super().__init__()
        if min(width, key_dim, value_dim) < 1:
            raise ValueError("dimensions must be positive")
        self.stateless_control = False
        self.rls_memory = False
        self.diagonal_memory = False
        self.diagonal_chunked = False
        self.residual_write = False
        self.parallel_scan = False
        self.chunked_scan = False
        self.chunk_size = 32
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.project = torch.nn.Linear(width, 3 * key_dim + 2 * value_dim + 1)
        self.output = torch.nn.Linear(value_dim, width, bias=False)

    @torch.no_grad()
    def initialize_retention(self, min_half_life=2.0, max_half_life=1024.0):
        """Optional log-spaced decay initialization; existing defaults unchanged."""
        if not (math.isfinite(min_half_life) and math.isfinite(max_half_life)
                and 0 < min_half_life <= max_half_life):
            raise ValueError("invalid half-life range")
        half = torch.linspace(math.log(min_half_life), math.log(max_half_life),
                              self.key_dim, device=self.project.bias.device,
                              dtype=torch.float64).exp()
        logits = -torch.expm1(-math.log(2.0) / half)
        logits = torch.log1p(-logits) - torch.log(logits)
        start = 2 * self.key_dim
        self.project.weight[start:start+self.key_dim].zero_()
        self.project.bias[start:start+self.key_dim].copy_(logits)
        return self

    def forward(self, x, state=None):
        if x.ndim != 3:
            raise ValueError("expected batch-major [batch, time, width]")
        if self.rls_memory or self.diagonal_memory:
            if self.rls_memory and self.diagonal_memory:
                raise ValueError('select one ridge backend')
            if self.stateless_control or self.parallel_scan or self.chunked_scan:
                raise ValueError('RLS requires serial historical memory')
            k, q, d, v, w, b = self.project(x).split(
                (self.key_dim, self.key_dim, self.key_dim, self.value_dim, self.value_dim, 1), dim=-1)
            weight = b.sigmoid().sqrt()
            k = F.normalize(k, dim=-1) * weight
            q = F.normalize(q, dim=-1)
            w = w.sigmoid() * v * weight
            if state is not None:
                if state.shape != (x.shape[0], self.key_dim, self.value_dim + (1 if self.diagonal_memory else self.key_dim)) or state.dtype != torch.float64 or state.device != x.device:
                    raise ValueError('incompatible RLS streaming state')
                state = (state[..., :self.value_dim], state[..., self.value_dim:])
            if self.diagonal_memory:
                if state is not None:
                    state = (state[0], state[1].squeeze(-1))
                if self.diagonal_chunked and k.shape[1]:
                    if self.chunk_size < 1:
                        raise ValueError('chunk size must be positive')
                    parts = []
                    for start in range(0, k.shape[1], self.chunk_size):
                        end = start + self.chunk_size
                        part, state = diagonal_ridge_chunk(k[:, start:end], w[:, start:end], q[:, start:end], state)
                        parts.append(part)
                    reads = torch.cat(parts, dim=1)
                    memory, diagonal = state
                else:
                    reads, (memory, diagonal) = diagonal_ridge_scan(k, w, q, state)
                return self.output(reads), torch.cat((memory, diagonal.unsqueeze(-1)), dim=-1)
            reads, (memory, precision) = rls_scan(k, w, q, state)
            return self.output(reads), torch.cat((memory, precision), dim=-1)
        shape = (x.shape[0], self.key_dim, self.value_dim)
        if state is None:
            state = x.new_zeros(shape)
        elif state.shape != shape or state.dtype != x.dtype or state.device != x.device:
            raise ValueError("incompatible streaming state")
        if x.shape[1] == 0:
            return x, state
        k, q, d, v, w, b = self.project(x).split(
            (self.key_dim, self.key_dim, self.key_dim, self.value_dim, self.value_dim, 1), dim=-1)
        k = F.normalize(k, dim=-1)
        q = F.normalize(q, dim=-1)
        d = d.sigmoid()
        w = w.sigmoid() * v
        b = b.sigmoid()
        if self.residual_write:
            w = b * w
        if self.stateless_control:
            # Zero history makes erase and decay irrelevant. Evaluate all tokens together.
            reads = (q * k).sum(-1, keepdim=True) * w
            return self.output(reads), k[:, -1].unsqueeze(-1) * w[:, -1].unsqueeze(-2)
        if self.chunked_scan:
            reads, state = chunked_memory_scan(k, q, d, w, b, state, block=self.chunk_size)
            return self.output(reads), state
        if self.parallel_scan:
            reads, state = affine_memory_scan(k, q, d, w, b, state)
            return self.output(reads), state
        reads = []
        for kt, qt, dt, wt, bt in zip(
            k.unbind(1), q.unbind(1), d.unbind(1), w.unbind(1), b.unbind(1)
        ):
            state = state * dt.unsqueeze(-1)
            read = torch.bmm(kt.unsqueeze(1), state).squeeze(1)
            state = state + kt.unsqueeze(-1) * (wt - bt * read).unsqueeze(-2)
            reads.append(torch.bmm(qt.unsqueeze(1), state).squeeze(1))
        return self.output(torch.stack(reads, dim=1)), state


def affine_memory_scan(k, q, d, w, b, initial):
    """Exact associative affine prefix reference; dense K² cost, not default."""
    if k.shape[1] == 0:
        return w, initial
    eye = torch.eye(k.shape[-1], dtype=k.dtype, device=k.device)
    a = (eye - b.unsqueeze(-1) * k.unsqueeze(-1) * k.unsqueeze(-2)) * d.unsqueeze(-2)
    z = k.unsqueeze(-1) * w.unsqueeze(-2)
    stride = 1
    while stride < k.shape[1]:
        right = a[:, stride:]
        z = torch.cat((z[:, :stride], right @ z[:, :-stride] + z[:, stride:]), dim=1)
        a = torch.cat((a[:, :stride], right @ a[:, :-stride]), dim=1)
        stride *= 2
    states = a @ initial.unsqueeze(1) + z
    reads = (q.unsqueeze(-2) @ states).squeeze(-2)
    return reads, states[:, -1]
