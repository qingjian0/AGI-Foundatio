import torch
from torch import nn
from torch.nn.functional import normalize


class CAAM(nn.Module):
    def __init__(self,d=32,r=19):
        super().__init__()
        self.k=nn.Linear(d,r)
        self.q=nn.Linear(d,r)
        self.v=nn.Linear(d,d)
        self.router=nn.Linear(d+1,3)
    def forward(self,x,state=None):
        b,_t,d=x.shape
        r=self.k.out_features
        s,p,c=state if state is not None else (x.new_zeros(b,r,d),torch.eye(r,device=x.device,dtype=x.dtype).expand(b,-1,-1)*10,x.new_ones(b,r))
        out=[]
        for z in x.unbind(1):
            k,q=normalize(self.k(z),dim=-1),normalize(self.q(z),dim=-1)
            e=self.v(z)-(k[:,None]@s).squeeze(1)
            u=(p@k[:,:,None]).squeeze(-1)
            g=u/(1+(k*u).sum(-1,keepdim=True))
            c=c+k.square()
            h=k/c
            h=h/(1+(k*h).sum(-1,keepdim=True))
            w=self.router(torch.cat((z,e.square().mean(-1,keepdim=True)),-1)).softmax(-1)
            gain=(torch.stack((k,h,g),-1)*w[:,None]).sum(-1)
            s=s+gain[:,:,None]*e[:,None,:]
            p=p-g[:,:,None]*u[:,None,:]
            p=(p+p.transpose(-1,-2))*.5
            out.append((q[:,None]@s).squeeze(1))
        return torch.stack(out,1),(s,p,c)
def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=CAAM()
    x=torch.randn(2,33,32)
    y,s=m(x)
    a,c=m(x[:,:11])
    b,t=m(x[:,11:],c)
    torch.testing.assert_close(y,torch.cat((a,b),1))
    for u,v in zip(s,t): torch.testing.assert_close(u,v)
    y.square().mean().backward()
    for p in m.parameters(): assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum()>0
    print("PASS CAAM")
if __name__=="__main__": smoke()
