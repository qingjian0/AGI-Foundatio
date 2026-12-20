"""Headwise delta reference: state scales as d*d/heads."""
import torch
from torch import nn
from torch.nn import functional as F


class HeadwiseMemory(nn.Module):
    def __init__(self,d=128,heads=4):
        super().__init__()
        assert d%heads==0
        self.h,self.p=heads,d//heads
        self.proj=nn.Linear(d,4*d)
        self.gate=nn.Linear(d,2*heads)
        self.out=nn.Linear(d,d)
    def forward(self,x,state=None):
        b,t,d=x.shape
        q,k,v,w=self.proj(x).reshape(b,t,4,self.h,self.p).unbind(2)
        decay,beta=self.gate(x).reshape(b,t,2,self.h).sigmoid().unbind(2)
        q,k=F.normalize(q.float(),dim=-1),F.normalize(k.float(),dim=-1)
        s=x.new_zeros(b,self.h,self.p,self.p,dtype=torch.float32) if state is None else state
        ys=[]
        for i in range(t):
            s=s*decay[:,i,:,None,None].float()
            key=k[:,i]
            err=v[:,i].float()*w[:,i].sigmoid().float()-torch.einsum("bhp,bhpq->bhq",key,s)
            s=s+beta[:,i,:,None,None].float()*key[...,None]*err[...,None,:]
            ys.append(torch.einsum("bhp,bhpq->bhq",q[:,i],s))
        return self.out(torch.stack(ys,1).reshape(b,t,d).to(x.dtype)),s

def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    for h in (1,2,4,8):
        m=HeadwiseMemory(128,h)
        x=torch.randn(2,33,128)
        y,s=m(x)
        a,z=m(x[:,:11])
        b,z=m(x[:,11:],z)
        torch.testing.assert_close(y,torch.cat((a,b),1),atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(s,z,atol=2e-5,rtol=2e-5)
        y.square().mean().backward()
        assert all(p.grad.isfinite().all() for p in m.parameters())
        print({"heads": h,"state_elements": s.numel()//2,"params": sum(p.numel() for p in m.parameters())},flush=True)
if __name__=="__main__":
    smoke()
