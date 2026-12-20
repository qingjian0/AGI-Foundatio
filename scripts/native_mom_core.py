"""MoM-inspired dense reference; sparse state updates, not sparse compute."""
import torch
from native_stable_delta import step
from torch import nn
from torch.nn import functional as F


class MemoryMixture(nn.Module):
    def __init__(self,d=32,banks=4,topk=2):
        super().__init__()
        assert 1<=topk<=banks
        self.d,self.banks,self.topk=d,banks,topk
        self.router=nn.Linear(d,banks)
        self.proj=nn.Linear(d,6*d)
    def forward(self,x,state=None):
        B,T,D=x.shape
        if state is None:
            state=x.new_zeros(B,self.banks+1,D,D,dtype=torch.float32)
        p=self.router(x).softmax(-1)
        weights,idx=p.topk(self.topk,dim=-1)
        weights=weights/weights.sum(-1,keepdim=True)
        mix=torch.zeros_like(p).scatter(-1,idx,weights)
        active=mix>0
        q,k,v,d,b,w=self.proj(x).chunk(6,-1)
        q=F.normalize(q,dim=-1)
        out=[]
        for t in range(T):
            args=[a[:,t,None,:].expand(-1,self.banks+1,-1) for a in (k,v,d.sigmoid(),b.sigmoid(),w.sigmoid())]
            candidate=step(state,*args)
            mask=torch.cat((active[:,t],torch.ones_like(active[:,t,:1])),1)
            state=torch.where(mask[...,None,None],candidate,state)
            reads=(q[:,t,None,None,:].float()@state).squeeze(-2)
            out.append(reads[:,-1]+(reads[:,:-1]*mix[:,t,:,None]).sum(1))
        load=active.float().mean((0,1))/self.topk
        aux=self.banks*(load*p.mean((0,1))).sum()
        return torch.stack(out,1),state,aux

def smoke():
    torch.manual_seed(17)
    m=MemoryMixture()
    x=torch.randn(2,19,32)
    y,s,a=m(x)
    y1,s1,_=m(x[:,:7])
    y2,s2,_=m(x[:,7:],s1)
    torch.testing.assert_close(y,torch.cat((y1,y2),1))
    torch.testing.assert_close(s,s2)
    (y.square().mean()+.01*a).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    print("PASS routed state streaming and gradients")
if __name__=="__main__":
    torch.set_num_threads(1)
    smoke()
