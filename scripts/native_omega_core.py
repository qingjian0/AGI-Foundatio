"""Unified candidate; soft adaptive depth is not compute skipping."""
import torch
from native_rope_lm import RotaryLM
from torch import nn


class OmegaLM(RotaryLM):
    def __init__(self,d=32,layers=2,vocab=256,window=16,steps=4):
        super().__init__(d,layers,vocab,window)
        self.cross=nn.Parameter(torch.zeros(max(0,layers-1),d))
        self.refine=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))
        self.halt=nn.Linear(d,1)
        self.steps=steps
    def forward(self,tokens):
        x=self.emb(tokens)
        aux=[]
        anchor=x
        for i,block in enumerate(self.blocks):
            if i:
                x=x+self.cross[i-1].tanh()*anchor
            x,a=block(x)
            if i==0:
                anchor=x
            aux.append(a)
        rem=torch.ones_like(x[...,:1])
        out=torch.zeros_like(x)
        depth=torch.zeros_like(rem)
        for i in range(self.steps):
            x=x+self.refine(x)
            w=rem if i==self.steps-1 else rem*self.halt(x).sigmoid()
            out=out+w*x
            depth=depth+w*(i+1)
            rem=rem-w
        return self.norm(out)@self.emb.weight.T,torch.stack(aux).mean()+.001*depth.mean()

def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=OmegaLM()
    x=torch.randint(256,(2,33))
    y,a=m(x)
    torch.testing.assert_close(y[:,:13],m(x[:,:13])[0],atol=5e-5,rtol=5e-5)
    (y.square().mean()+a).backward()
    for p in (m.cross,m.halt.weight,m.refine[1].weight):
        assert p.grad.isfinite().all() and p.grad.abs().sum()>0
    print("PASS unified omega",sum(p.numel() for p in m.parameters()))
if __name__=="__main__":
    smoke()
