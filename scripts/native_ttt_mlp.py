"""Independent nonlinear fast-weight reference, not full TTT reproduction."""
import torch
from torch import nn


class FastMLP(nn.Module):
    def __init__(self,d=16,h=32):
        super().__init__()
        self.a=nn.Parameter(torch.randn(d,h)*d**-.5)
        self.b=nn.Parameter(torch.randn(h,d)*h**-.5)
        self.views=nn.Linear(d,3*d)
        self.rate=nn.Linear(d,1)
    def forward(self,x,state=None):
        a,b=state if state is not None else (self.a.expand(x.size(0),-1,-1),self.b.expand(x.size(0),-1,-1))
        out=[]
        for token in x.unbind(1):
            k,v,q=self.views(token).chunk(3,-1)
            h=(k[:,None,:]@a).tanh()
            err=h@b-v[:,None,:]
            da=k[:,:,None]@((err@b.transpose(-1,-2))*(1-h.square()))
            db=h.transpose(-1,-2)@err
            lr=.01*self.rate(token).sigmoid()[:,:,None]
            a,b=a-lr*da,b-lr*db
            out.append(((q[:,None,:]@a).tanh()@b).squeeze(1))
        return torch.stack(out,1),(a,b)
def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=FastMLP()
    x=torch.randn(2,33,16)
    y,s=m(x)
    a,c=m(x[:,:11])
    b,t=m(x[:,11:],c)
    torch.testing.assert_close(y,torch.cat((a,b),1))
    for u,v in zip(s,t): torch.testing.assert_close(u,v)
    y.square().mean().backward()
    for p in m.parameters(): assert p.grad is not None and p.grad.isfinite().all()
    print("PASS nonlinear fast weights")
if __name__=="__main__": smoke()
