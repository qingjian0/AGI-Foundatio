"""Exact chunkwise scalar gated delta reference, not fused GDN2."""
import torch
from torch.nn import functional as F


def chunk(s,k,v,b):
    # k: B,T,D; v: B,T,V; b: B,T
    gram=k@k.transpose(-1,-2)
    eye=torch.eye(k.size(1),device=k.device,dtype=k.dtype)
    mat=eye+(b[...,None]*gram).tril(-1)
    rhs=b[...,None]*(v-k@s)
    e=torch.linalg.solve_triangular(mat,rhs,upper=False,unitriangular=True)
    return s+k.transpose(-1,-2)@e

def sequential(s,k,v,b):
    for i in range(k.size(1)):
        key=k[:,i:i+1]
        err=b[:,i,None,None]*(v[:,i:i+1]-key@s)
        s=s+key.transpose(-1,-2)@err
    return s

def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    for d in (16,32,64):
        for t in (1,7,16,32,64):
            args=[torch.randn(2,d,d,dtype=torch.float64),F.normalize(torch.randn(2,t,d,dtype=torch.float64),dim=-1),torch.randn(2,t,d,dtype=torch.float64),torch.rand(2,t,dtype=torch.float64)]
            args=[x.requires_grad_() for x in args]
            a=chunk(*args)
            z=sequential(*args)
            torch.testing.assert_close(a,z,atol=1e-9,rtol=1e-9)
            ga=torch.autograd.grad(a.square().mean(),args)
            gz=torch.autograd.grad(z.square().mean(),args)
            for x,y in zip(ga,gz):
                torch.testing.assert_close(x,y,atol=1e-9,rtol=1e-9)
            print({"d": d,"t": t,"forward_gradient": "PASS"},flush=True)
if __name__=="__main__":
    smoke()
