"""Stable GDN2 reference recurrence, arXiv:2611.34051."""
import torch
from torch.nn import functional as F


def step(s,k,v,d,b,w,stable=True):
    k=F.normalize(k.float(),dim=-1)
    s=s.float()*d[...,None]
    z=w*v
    if stable:
        u=b.sqrt()*k
        r=(1-d.square()).clamp_min(0).sqrt()*(k-u)
        a=u
        write=u+r
    else:
        a=b*k
        u=k
        write=k
    return s-u[...,None]*(a[...,None]*s).sum(-2,keepdim=True)+write[...,None]*z[...,None,:]

def smoke():
    torch.manual_seed(17)
    s=torch.randn(4,32,32)
    initial=s.norm(dim=(-2,-1))
    for t in range(16384):
        k=torch.randn(4,32)
        b=torch.rand(4,32)
        d=torch.ones_like(b)
        s=step(s,k,torch.zeros_like(k),d,b,b)
        assert torch.isfinite(s).all()
        assert (s.norm(dim=(-2,-1))<=initial+1e-4).all()
    print("PASS no-write stability",s.norm().item())
    s=torch.zeros(4,32,32)
    for t in range(16384):
        k=torch.randn(4,32)
        v=F.normalize(torch.randn_like(k),dim=-1)
        b=torch.rand_like(k)
        d=0.99+0.01*torch.rand_like(k)
        s=step(s,k,v,d,b,b)
        assert torch.isfinite(s).all()
        assert (s.norm(dim=(-2,-1)) <= (1.5*(t+1))**0.5+1e-4).all()
    print("PASS bounded writes",s.norm().item())

if __name__=="__main__":
    torch.set_num_threads(1)
    smoke()
