"""Causal token-wise adaptive depth; dense training reference."""
import torch
from native_lm_bounded import BoundedLM
from torch import nn


class AdaptiveLM(BoundedLM):
    def __init__(self,d=32,layers=2,vocab=256,window=16,steps=4):
        super().__init__(d,layers,vocab,window)
        self.steps=steps
        self.refine=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))
        self.halt=nn.Linear(d,1)
    def forward(self,tokens,details=False):
        x=self.emb(tokens)
        aux=[]
        for block in self.blocks:
            x,a=block(x)
            aux.append(a)
        remaining=torch.ones_like(x[...,:1])
        out=torch.zeros_like(x)
        depth=torch.zeros_like(remaining)
        for i in range(self.steps):
            x=x+self.refine(x)
            weight=remaining if i==self.steps-1 else remaining*self.halt(x).sigmoid()
            out=out+weight*x
            depth=depth+weight*(i+1)
            remaining=remaining-weight
        logits=self.norm(out)@self.emb.weight.T
        loss=torch.stack(aux).mean()+.001*depth.mean()
        return (logits,loss,depth) if details else (logits,loss)

def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=AdaptiveLM()
    x=torch.randint(256,(2,24))
    y,a,d=m(x,True)
    assert d.min()>=1-1e-5 and d.max()<=m.steps+1e-5
    torch.testing.assert_close(y[:,:12],m(x[:,:12])[0],atol=5e-5,rtol=5e-5)
    (y.square().mean()+a).backward()
    assert m.halt.weight.grad.isfinite().all() and m.halt.weight.grad.abs().sum()>0
    print("PASS adaptive depth",float(d.mean().detach()))
if __name__=="__main__":
    smoke()
