"""Independent state-feedback pilot inspired by arXiv:2611.26637; not a reproduction."""
import torch
from native_headwise_memory import HeadwiseMemory
from torch import nn


class FeedbackMemory(nn.Module):
    def __init__(self,d=128,heads=4,chunk=16):
        super().__init__()
        self.mem=HeadwiseMemory(d,heads)
        self.chunk=chunk
        self.gate=nn.Linear(2,1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias,4.)
    def forward(self,x,state=None):
        ys=[]
        for z in x.split(self.chunk,dim=1):
            old=state
            y,state=self.mem(z,state)
            ys.append(y)
            old=torch.zeros_like(state) if old is None else old
            features=torch.stack((state.abs(),(state-old).abs()),-1)
            state=state*self.gate(features).sigmoid().squeeze(-1)
        return torch.cat(ys,1),state

def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=FeedbackMemory()
    x=torch.randn(2,48,128)
    y,s=m(x)
    a,z=m(x[:,:16])
    b,z=m(x[:,16:],z)
    torch.testing.assert_close(y,torch.cat((a,b),1),atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(s,z,atol=2e-5,rtol=2e-5)
    (y.square().mean()+s.square().mean()).backward()
    assert m.gate.weight.grad.isfinite().all() and m.gate.weight.grad.abs().sum()>0
    print("PASS state feedback aligned chunks")
if __name__=="__main__":
    smoke()
