"""Optimizer pilot on identical initial weights and synthetic batches."""
import copy

import torch
from native_lm_bounded import BoundedLM
from native_lm_compete import batch
from torch.nn import functional as F


def main():
    torch.set_num_threads(1)
    if not hasattr(torch.optim,"Muon"):
        raise RuntimeError("PyTorch with torch.optim.Muon required")
    for seed in (17,29,43):
        torch.manual_seed(seed)
        base=BoundedLM()
        for mode in ("adamw","muon"):
            model=copy.deepcopy(base)
            matrix=[p for name,p in model.named_parameters() if p.ndim==2 and name!="emb.weight"]
            ids={id(p) for p in matrix}
            other=[p for p in model.parameters() if id(p) not in ids]
            opts=[torch.optim.AdamW(model.parameters(),lr=.002)] if mode=="adamw" else [torch.optim.Muon(matrix,lr=.02),torch.optim.AdamW(other,lr=.002)]
            g=torch.Generator().manual_seed(seed)
            for i in range(100):
                x=batch(g)
                for opt in opts:
                    opt.zero_grad()
                y,a=model(x[:,:-1])
                loss=F.cross_entropy(y[:,8:].reshape(-1,256),x[:,9:].reshape(-1))+.01*a
                loss.backward()
                for opt in opts:
                    opt.step()
            with torch.no_grad():
                x=batch(torch.Generator().manual_seed(seed+1000),32)
                y,_=model(x[:,:-1])
                loss=F.cross_entropy(y[:,8:].reshape(-1,256),x[:,9:].reshape(-1))
                acc=(y[:,8:].argmax(-1)==x[:,9:]).float().mean()
            print({"seed": seed,"optimizer": mode,"loss": float(loss),"accuracy": float(acc)},flush=True)
if __name__=="__main__":
    main()
