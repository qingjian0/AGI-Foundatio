"""Unified LM with bounded local attention reference."""
import torch
from native_mom_lm import Block, NativeLM
from native_window_attention import local


class BoundedBlock(Block):
    def forward(self,x):
        z=self.norm(x)
        m,_,aux=self.mem(z)
        q,k,v=self.qkv(z).chunk(3,-1)
        a=local(q,k,v,self.window)
        x=x+self.out(torch.cat((m,a),-1))
        return x+self.ff(x),aux

class BoundedLM(NativeLM):
    def __init__(self,d=32,layers=2,vocab=256,window=16):
        super().__init__(d,layers,vocab,window)
        self.blocks=torch.nn.ModuleList(BoundedBlock(d,window) for _ in range(layers))

def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    ref=NativeLM()
    model=BoundedLM()
    model.load_state_dict(ref.state_dict())
    x=torch.randint(256,(2,65))
    a,aux=model(x)
    b,refaux=ref(x)
    torch.testing.assert_close(a,b,atol=5e-5,rtol=5e-5)
    torch.testing.assert_close(aux,refaux)
    a.square().mean().backward()
    b.square().mean().backward()
    for p,q in zip(model.parameters(),ref.parameters()):
        if p.grad is None or q.grad is None:
            assert p.grad is None and q.grad is None
        else:
            torch.testing.assert_close(p.grad,q.grad,atol=1e-4,rtol=1e-4)
    print("PASS unified bounded LM equivalence")
if __name__=="__main__":
    smoke()
