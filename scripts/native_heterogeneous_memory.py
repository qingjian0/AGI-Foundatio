import torch
from native_ttt_mlp import FastMLP
from torch import nn
from torch.nn.functional import normalize


class HybridMemory(nn.Module):
    def __init__(self,d=16):
        super().__init__()
        self.d=d
        self.views=nn.Linear(d,3*d)
        self.router=nn.Linear(d,3)
        self.fast=FastMLP(d,2*d)
    def forward(self,x,state=None):
        b,_t,d=x.shape
        if state is None:
            s=x.new_zeros(b,d,d)
            r=s.clone()
            p=torch.eye(d,device=x.device,dtype=x.dtype).expand(b,-1,-1).clone()
            f=None
        else:
            s,r,p,f=state
        z,f=self.fast(x,f)
        outputs=[]
        for i,token in enumerate(x.unbind(1)):
            k,v,q=self.views(token).chunk(3,-1)
            k=normalize(k,dim=-1)
            q=normalize(q,dim=-1)
            s=s+k[:,:,None]*(v-(k[:,None,:]@s).squeeze(1))[:,None,:]
            u=(p@k[:,:,None]).squeeze(-1)
            g=u/(1+(k*u).sum(-1,keepdim=True))
            r=r+g[:,:,None]*(v-(k[:,None,:]@r).squeeze(1))[:,None,:]
            p=p-g[:,:,None]*u[:,None,:]
            y=torch.stack(((q[:,None,:]@s).squeeze(1),(q[:,None,:]@r).squeeze(1),z[:,i]),1)
            outputs.append((self.router(token).softmax(-1)[:,:,None]*y).sum(1))
        return torch.stack(outputs,1),(s,r,p,f)
def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=HybridMemory()
    x=torch.randn(2,33,16)
    y,_=m(x)
    a,s=m(x[:,:11])
    b,_=m(x[:,11:],s)
    torch.testing.assert_close(y,torch.cat((a,b),1),atol=1e-5,rtol=1e-5)
    y.square().mean().backward()
    for p in m.parameters(): assert p.grad is not None and p.grad.isfinite().all()
    print("PASS heterogeneous memory")
if __name__=="__main__": smoke()
