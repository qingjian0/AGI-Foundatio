"""Sparse subsequence reference, not a fused GPU kernel."""
import torch
from native_stable_delta import step
from torch import nn
from torch.nn import functional as F


class SparseMoM(nn.Module):
    def __init__(self,d=32,banks=4,topk=2):
        super().__init__()
        assert 1<=topk<=banks
        self.d,self.banks,self.topk=d,banks,topk
        self.router=nn.Linear(d,banks)
        self.query=nn.Linear(d,d)
        self.projections=nn.ModuleList(nn.Linear(d,5*d) for _ in range(banks+1))
    def forward(self,x,state=None):
        B,T,D=x.shape
        p=self.router(x).softmax(-1)
        weights,idx=p.topk(self.topk,-1)
        mix=torch.zeros_like(p).scatter(-1,idx,weights/weights.sum(-1,keepdim=True))
        q=F.normalize(self.query(x),dim=-1)
        outputs=[]
        states=[]
        for batch in range(B):
            out=x.new_zeros(T,D)
            ss=[]
            for bank,proj in enumerate(self.projections):
                s=x.new_zeros(D,D,dtype=torch.float32) if state is None else state[batch,bank]
                ids=torch.arange(T,device=x.device) if bank==self.banks else (mix[batch,:,bank]>0).nonzero().flatten()
                k,v,d,b,w=proj(x[batch,ids]).chunk(5,-1)
                reads=[]
                for j in range(ids.numel()):
                    s=step(s,k[j],v[j],d[j].sigmoid(),b[j].sigmoid(),w[j].sigmoid())
                    reads.append((q[batch,ids[j]].float()@s).to(x.dtype))
                if reads:
                    y=torch.stack(reads)
                    if bank!=self.banks:
                        y=y*mix[batch,ids,bank,None]
                    out=out.index_add(0,ids,y)
                ss.append(s)
            outputs.append(out)
            states.append(torch.stack(ss))
        aux=self.banks*((mix>0).float().mean((0,1))/self.topk*p.mean((0,1))).sum()
        return torch.stack(outputs),torch.stack(states),aux

def smoke():
    torch.manual_seed(17)
    m=SparseMoM()
    x=torch.randn(2,31,32)
    y,s,a=m(x)
    y1,s1,_=m(x[:,:11])
    y2,s2,_=m(x[:,11:],s1)
    torch.testing.assert_close(y,torch.cat((y1,y2),1),atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(s,s2,atol=2e-5,rtol=2e-5)
    (y.square().mean()+.01*a).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    print("PASS sparse subsequence streaming and gradients")
if __name__=="__main__":
    torch.set_num_threads(1)
    smoke()
