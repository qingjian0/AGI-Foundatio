import torch
from torch import nn
from torch.nn.functional import normalize


class LearnedRLS(nn.Module):
    def __init__(self,d=32,r=19):
        super().__init__()
        self.key=nn.Linear(d,r)
        self.query=nn.Linear(d,r)
        self.value=nn.Linear(d,d)
        self.gate=nn.Linear(d+1,1)
    def forward(self,x,state=None):
        b,_t,d=x.shape
        r=self.key.out_features
        s,p=state if state is not None else (x.new_zeros(b,r,d),torch.eye(r,device=x.device,dtype=x.dtype).expand(b,-1,-1)*10)
        out=[]
        for z in x.unbind(1):
            k,q=normalize(self.key(z),dim=-1),normalize(self.query(z),dim=-1)
            v=self.value(z)
            err=v-(k[:,None]@s).squeeze(1)
            lam=.98+.02*self.gate(torch.cat((z,err.square().mean(-1,keepdim=True)),dim=-1)).sigmoid()
            u=(p@k[:,:,None]).squeeze(-1)
            g=u/(lam+(k*u).sum(-1,keepdim=True))
            s=s+g[:,:,None]*err[:,None,:]
            p=(p-g[:,:,None]*u[:,None,:])/lam[:,:,None]
            p=(p+p.transpose(-1,-2))*.5
            out.append((q[:,None]@s).squeeze(1))
        return torch.stack(out,1),(s,p)
def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=LearnedRLS()
    x=torch.randn(2,64,32)
    y,s=m(x)
    a,c=m(x[:,:17])
    b,t=m(x[:,17:],c)
    torch.testing.assert_close(y,torch.cat((a,b),1))
    for u,v in zip(s,t): torch.testing.assert_close(u,v)
    y.square().mean().backward()
    for p in m.parameters(): assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum()>0
    print("PASS learned RLS")
if __name__=="__main__": smoke()
