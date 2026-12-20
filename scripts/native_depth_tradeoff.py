"""Untrained reference benchmark; measures actual refinement work and CPU latency."""
import time

import torch
from native_hard_depth import hard_refine
from native_omega_core import OmegaLM
from torch.nn import functional as F


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        m=OmegaLM().eval()
        for length in (64,256,1024):
            x=torch.randn(2,length,32)
            z=x
            for _ in range(m.steps):
                z=z+m.refine(z)
            ref=F.log_softmax(m.norm(z)@m.emb.weight.T,-1)
            for threshold in (0.,.25,.5,.75,1.):
                for _ in range(2):
                    hard_refine(m,x,threshold)
                start=time.perf_counter()
                for _ in range(10):
                    y,_d,w=hard_refine(m,x,threshold)
                elapsed=(time.perf_counter()-start)/10
                pred=F.log_softmax(m.norm(y)@m.emb.weight.T,-1)
                kl=F.kl_div(pred,ref.exp(),reduction="sum")/(2*length)
                agreement=(pred.argmax(-1)==ref.argmax(-1)).float().mean()
                print({"seed": seed,"length": length,"threshold": threshold,"updates": w,"dense_updates": 2*length*m.steps,"seconds": elapsed,"kl": float(kl),"agreement": float(agreement)},flush=True)
if __name__=="__main__":
    main()
