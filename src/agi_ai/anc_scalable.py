"""Configurable ANC reference language model; no pretrained dependencies."""
import torch
from torch import nn

from agi_ai.anc_stable_memory import StableMemory
from agi_ai.anc_omega import tree_adjoint_scan


class ANCBlock(nn.Module):
    def __init__(self, width, group_dim, memory_dim=0):
        super().__init__()
        self.groups = width // group_dim
        self.group_dim = group_dim
        self.serial_adjoint = False
        self.certified_adjoint = False
        self.norm = nn.LayerNorm(width)
        self.input = nn.Linear(width, width)
        self.recurrent = nn.Parameter(torch.randn(self.groups, group_dim, group_dim) * 0.08)
        self.output = nn.Linear(width, width)
        self.memory = StableMemory(width, memory_dim, memory_dim) if memory_dim else None

    def forward(self, x, state=None):
        b, t, width = x.shape
        h, mem = (None, None) if state is None else state
        if h is None:
            h = x.new_zeros(b, self.groups, self.group_dim)
        if not t:
            return x, (h, mem)
        u = self.input(self.norm(x)).reshape(b, t, self.groups, self.group_dim)
        if self.certified_adjoint:
            states, h = tree_adjoint_scan(u, self.recurrent, h,
                                          newton=True, certified=True)
        elif self.serial_adjoint:
            states, h = tree_adjoint_scan(u, self.recurrent, h,
                                          newton=False, serial_backward=True)
        else:
            rows = []
            # Keep group-major state throughout the recurrent loop.
            hg = h.transpose(0, 1).contiguous()
            wt = self.recurrent.transpose(1, 2)
            for token in u.transpose(1, 2).permute(2, 1, 0, 3).unbind(0):
                hg = torch.tanh(token + torch.bmm(hg, wt))
                rows.append(hg)
            h = hg.transpose(0, 1)
            states = torch.stack(rows, 0).permute(2, 0, 1, 3).contiguous()
        y = self.output(states.reshape(b, t, width))
        if self.memory is not None:
            m, mem = self.memory(y, mem)
            y = y + m
        return x + y, (h, mem)


class ScalableANC(nn.Module):
    def __init__(self, width=128, layers=4, group_dim=8, memory_dim=0, vocab=256):
        super().__init__()
        if min(width, layers, group_dim, vocab) < 1 or width % group_dim or memory_dim < 0:
            raise ValueError("invalid ANC dimensions")
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(ANCBlock(width, group_dim, memory_dim) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def initialize_memory_retention(self, min_half_life=2.0, max_half_life=1024.0):
        """Initialize all native memory layers before training; opt-in only."""
        for block in self.blocks:
            if block.memory is not None:
                block.memory.initialize_retention(min_half_life, max_half_life)
        return self

    def use_serial_adjoint(self, enabled=True):
        for block in self.blocks:
            block.serial_adjoint = enabled
            block.certified_adjoint = False
        return self

    def use_certified_adjoint(self, enabled=True):
        for block in self.blocks:
            block.certified_adjoint = enabled
            block.serial_adjoint = False
        return self

    def use_memory_backend(self, backend="serial", block_size=32):
        """Select a shared-weight memory execution backend for every layer."""
        if backend not in ("serial", "affine", "chunked"):
            raise ValueError("unknown memory backend")
        if not isinstance(block_size, int) or block_size < 1:
            raise ValueError("invalid block size")
        for block in self.blocks:
            if block.memory is not None:
                block.memory.parallel_scan = backend == "affine"
                block.memory.chunked_scan = backend == "chunked"
                block.memory.chunk_size = block_size
        return self

    def forward(self, input_ids, state=None):
        if state is not None and len(state) != len(self.blocks):
            raise ValueError("incorrect layer state count")
        x = self.embed(input_ids)
        next_state = []
        for i, block in enumerate(self.blocks):
            x, s = block(x, None if state is None else state[i])
            next_state.append(s)
        return self.head(self.norm(x)), tuple(next_state)
