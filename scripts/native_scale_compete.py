import math
import time

import torch
from native_rope_lm import RotaryLM
from native_stream_loss import objective
from native_uncertainty_lm import Block
from torch import nn


class ScaledLM(RotaryLM):
    def __init__(self,d,layers,adaptive):
        super().__init__(d=d,layers=layers,vocab=256,window=16)
        self.blocks=nn.ModuleList([Block(d,16,adaptive) for _ in range(layers)])
def fixture(train):
    rows=[f"{a:02d}+{b:02d}={a+b:03d}\n" for a in range(100) for b in range(100) if ((a*101+b)%7!=0)==train]
    return torch.tensor([list(s.encode()) for s in rows])
def main():
    torch.set_num_threads(1)
    train,val=fixture(True),fixture(False)
    for seed in (17,29,43):
        for d,layers in ((32,2),(64,2),(64,4)):
            for adaptive in (False,True):
                torch.manual_seed(seed)
                m=ScaledLM(d,layers,adaptive)
                opt=torch.optim.AdamW(m.parameters(),lr=.002)
                g=torch.Generator().manual_seed(seed+100)
                start=time.perf_counter()
                for step in range(1,101):
                    x=train[torch.randint(len(train),(8,),generator=g)]
                    opt.zero_grad(set_to_none=True)
                    loss=objective(m,x,8,True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                    if step in (1,25,100):
                        with torch.no_grad():
                            z=val[torch.randperm(len(val),generator=torch.Generator().manual_seed(999))[:128]]
                            y=m(z[:,:-1])[0]
                            nll=nn.functional.cross_entropy(y.flatten(0,1),z[:,1:].reshape(-1))
                            acc=(y[:,5:8].argmax(-1)==z[:,6:9]).all(-1).float().mean()
                        print({"seed": seed,"d": d,"layers": layers,"adaptive": adaptive,"step": step,"parameters": sum(p.numel() for p in m.parameters()),"bpb": float(nll)/math.log(2),"answer_accuracy": float(acc),"seconds": time.perf_counter()-start},flush=True)
if __name__=='__main__':main()
