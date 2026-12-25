"""Differentiable fixed-state ridge memory reference, not a fused kernel."""
import torch
import torch.nn.functional as F
from torch import nn


class RidgeMemory(nn.Module):
    def __init__(self,width,k,v,decay=.98,alpha=.1):
        super().__init__()
        if min(width,k,v)<1 or not 0<decay<=1 or not alpha>0:
            raise ValueError("invalid memory configuration")
        self.k=k
        self.v=v
        self.decay=decay
        self.alpha=alpha
        self.project=nn.Linear(width,2*k+v)
        self.output=nn.Linear(v,width,bias=False)

    def forward(self,x,state=None):
        k,q,v=self.project(x).split((self.k,self.k,self.v),-1)
        k=F.normalize(k,dim=-1)
        q=F.normalize(q,dim=-1)
        eye=torch.eye(self.k,device=x.device,dtype=x.dtype)
        a,b=state if state is not None else (self.alpha*eye.expand(x.size(0),-1,-1),x.new_zeros(x.size(0),self.k,self.v))
        reads=[]
        for kt,qt,vt in zip(k.unbind(1),q.unbind(1),v.unbind(1)):
            a=self.decay*a+kt.unsqueeze(-1)*kt.unsqueeze(-2)+(1-self.decay)*self.alpha*eye
            b=self.decay*b+kt.unsqueeze(-1)*vt.unsqueeze(-2)
            reads.append((qt.unsqueeze(1)@torch.linalg.solve(a,b)).squeeze(1))
        return (self.output(torch.stack(reads,1)) if reads else x), (a,b)
