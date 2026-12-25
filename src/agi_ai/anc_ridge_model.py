"""Opt-in full-model candidate; existing ScalableANC defaults remain unchanged."""
from .anc_discounted_memory import RidgeMemory
from .anc_scalable import ScalableANC


class RidgeANC(ScalableANC):
    def __init__(self, width=128, layers=4, group_dim=8, memory_dim=16,
                 vocab=256, decay=.98, alpha=.1):
        if memory_dim < 1:
            raise ValueError("memory_dim must be positive")
        super().__init__(width, layers, group_dim, 0, vocab)
        for block in self.blocks:
            block.memory = RidgeMemory(width, memory_dim, memory_dim, decay, alpha)

    def use_memory_backend(self, backend="serial", block_size=32):
        if backend != "serial":
            raise ValueError("ridge reference supports serial only")
        return self

    def initialize_memory_retention(self, *args, **kwargs):
        raise ValueError("ridge retention is configured by decay")
