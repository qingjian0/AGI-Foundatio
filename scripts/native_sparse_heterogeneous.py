import torch
from native_ttt_mlp import FastMLP
from torch import nn
from torch.nn.functional import normalize


class SparseHybrid(nn.Module):
    def __init__(self,d=16,k=2):
        super().__init__()
        assert 1<=k<=3
        self.d,self.k=d,k
        self.router=nn.Linear(d,3)
        self.views=nn.Linear(d,3*d)
        self.fast=FastMLP(d,2*d)
    def forward(self,x,state=None):
        b,_t,d=x.shape
        if state is None:
            s=x.new_zeros(b,d,d)
            r=s.clone()
            p=torch.eye(d,device=x.device,dtype=x.dtype).expand(b,-1,-1).clone()
            a=self.fast.a.expand(b,-1,-1)
            c=self.fast.b.expand(b,-1,-1)
        else:
            s,r,p,a,c=state
        probs=self.router(x).softmax(-1)
        weights,ids=probs.topk(self.k,dim=-1)
        weights=weights/weights.sum(-1,keepdim=True)
        out=[]
        for i,token in enumerate(x.unbind(1)):
            y=torch.zeros_like(token)
            for e in range(3):
                w=(weights[:,i]*(ids[:,i]==e)).sum(-1)
                ix=(ids[:,i]==e).any(-1).nonzero().flatten()
                if not ix.numel(): continue
                z=token[ix]
                if e==2:
                    h,(aa,cc)=self.fast(z[:,None],(a[ix],c[ix]))
                    a,c=a.index_copy(0,ix,aa),c.index_copy(0,ix,cc)
                    h=h[:,0]
                else:
                    k,v,q=self.views(z).chunk(3,-1)
                    k,q=normalize(k,dim=-1),normalize(q,dim=-1)
                    m=s[ix] if e==0 else r[ix]
                    u=k
                    if e==1:
                        pp=p[ix]
                        u=(pp@k[:,:,None]).squeeze(-1)
                        g=u/(1+(k*u).sum(-1,keepdim=True))
                        p=p.index_copy(0,ix,pp-g[:,:,None]*u[:,None,:])
                        u=g
                    m=m+u[:,:,None]*(v-(k[:,None,:]@m).squeeze(1))[:,None,:]
                    if e==0: s=s.index_copy(0,ix,m)
                    else: r=r.index_copy(0,ix,m)
                    h=(q[:,None,:]@m).squeeze(1)
                y=y.index_add(0,ix,h*w[ix,None])
            out.append(y)
        freq=torch.nn.functional.one_hot(ids,3).float().mean((0,1,2))
        aux=3*(freq*probs.mean((0,1))).sum()
        return torch.stack(out,1),(s,r,p,a,c),aux
def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    for k in (1,2,3):
        m=SparseHybrid(k=k)
        x=torch.randn(2,33,16)
        y,s,aux=m(x)
        u,z,_=m(x[:,:11])
        v,t,_=m(x[:,11:],z)
        torch.testing.assert_close(y,torch.cat((u,v),1),atol=1e-5,rtol=1e-5)
        for a,b in zip(s,t): torch.testing.assert_close(a,b)
        (y.square().mean()+.01*aux).backward()
        assert m.router.weight.grad.isfinite().all()
        print({"k": k,"active_fraction": k/3},flush=True)
if __name__=="__main__": smoke()
