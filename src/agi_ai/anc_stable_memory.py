"""Reference ANC memory candidate; not a fused training kernel."""
import torch
import torch.nn.functional as F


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
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.project = torch.nn.Linear(width, 3 * key_dim + 2 * value_dim + 1)
        self.output = torch.nn.Linear(value_dim, width, bias=False)

    def forward(self, x, state=None):
        if x.ndim != 3:
            raise ValueError("expected batch-major [batch, time, width]")
        shape = (x.shape[0], self.key_dim, self.value_dim)
        if state is None:
            state = x.new_zeros(shape)
        elif state.shape != shape or state.dtype != x.dtype or state.device != x.device:
            raise ValueError("incompatible streaming state")
        if x.shape[1] == 0:
            return x, state
        k, q, d, v, w, b = self.project(x).split(
            (self.key_dim, self.key_dim, self.key_dim, self.value_dim, self.value_dim, 1), dim=-1)
        reads = []
        for kt, qt, dt, vt, wt, bt in zip(
            k.unbind(1), q.unbind(1), d.unbind(1), v.unbind(1), w.unbind(1), b.unbind(1)
        ):
            state = stable_memory_step(state, kt, vt, bt, wt, dt)
            reads.append(torch.einsum("bk,bkv->bv", F.normalize(qt, dim=-1), state))
        return self.output(torch.stack(reads, dim=1)), state
