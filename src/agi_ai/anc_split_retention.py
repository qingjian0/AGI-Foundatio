"""Parameter-preserving split retention memory with independent bank erasure."""
import torch
from torch.nn import functional as F

from .anc_chunked_memory import chunked_memory_scan
from .anc_stable_memory import StableMemory


class SplitRetentionMemory(StableMemory):
    """Reuse projection dimensions; split key rows, share value and output."""
    def forward(self, x, state=None):
        if self.key_dim < 2:
            raise ValueError("split memory needs at least two key rows")
        shape = (x.shape[0], self.key_dim, self.value_dim)
        if state is None:
            state = x.new_zeros(shape)
        if state.shape != shape or state.dtype != x.dtype or state.device != x.device:
            raise ValueError("incompatible streaming state")
        if not x.shape[1]:
            return x, state
        k, q, d, v, w, b = self.project(x).split(
            (self.key_dim, self.key_dim, self.key_dim, self.value_dim, self.value_dim, 1), dim=-1)
        d, w, b = d.sigmoid(), w.sigmoid() * v, b.sigmoid()
        cut = self.key_dim // 2
        reads, states = [], []
        # Query energy provides a learned, parameter-free bank routing gate.
        energy = torch.stack((q[..., :cut].square().mean(-1),
                              q[..., cut:].square().mean(-1)), dim=-1)
        gates = energy.softmax(-1)
        for i, sl in enumerate((slice(None, cut), slice(cut, None))):
            r, s = chunked_memory_scan(F.normalize(k[..., sl], dim=-1),
                F.normalize(q[..., sl], dim=-1), d[..., sl], w, b,
                state[..., sl, :], block=self.chunk_size)
            reads.append(r * gates[..., i:i+1])
            states.append(s)
        return self.output(reads[0] + reads[1]), torch.cat(states, dim=-2)
