"""Native adaptive-ridge candidate using an unchanged ScalableANC backbone."""
from .anc_ridge_model import RidgeANC
from .anc_adaptive_ridge import AdaptiveRidgeMemory
from .anc_scalable import ScalableANC


class AdaptiveRidgeANC(RidgeANC):
    def __init__(self,width=128,layers=4,group_dim=8,memory_dim=16,
                 vocab=256,decay=.98,alpha=.1,min_decay=.9,max_decay=.9999,
                 fixed_decay=False):
        if memory_dim < 1:
            raise ValueError("memory_dim must be positive")
        ScalableANC.__init__(self,width,layers,group_dim,0,vocab)
        for block in self.blocks:
            block.memory = AdaptiveRidgeMemory(width,memory_dim,memory_dim,decay,alpha,
                                              min_decay,max_decay,fixed_decay)
