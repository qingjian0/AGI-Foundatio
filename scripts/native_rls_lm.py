import torch
from native_learned_rls import LearnedRLS
from native_rope import rope
from native_rope_lm import RotaryBlock, RotaryLM
from native_window_attention import local
from torch import nn


class RLSBlock(RotaryBlock):
    def __init__(self,d,window):
        super().__init__(d,window)
        self.mem=LearnedRLS(d,max(1,int(.61803398875*d)))
    def forward(self,x):
        z=self.norm(x)
        m,_=self.mem(z)
        q,k,v=self.qkv(z).chunk(3,-1)
        a=local(rope(q),rope(k),v,self.window)
        x=x+self.out(torch.cat((m,a),-1))
        return x+self.ff(x),x.new_zeros(())
class RLSLM(RotaryLM):
    def __init__(self,d=32,layers=2,vocab=256,window=16):
        super().__init__(d,layers,vocab,window)
        self.blocks=nn.ModuleList(RLSBlock(d,window) for _ in range(layers))
def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=RLSLM()
    x=torch.randint(256,(2,33))
    y,_=m(x)
    torch.testing.assert_close(y[:,:13],m(x[:,:13])[0],atol=5e-5,rtol=5e-5)
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    for _ in range(3):
        opt.zero_grad()
        y,_=m(x[:,:-1])
        loss=nn.functional.cross_entropy(y.flatten(0,1),x[:,1:].flatten())
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
        opt.step()
    print("PASS RLS language model",float(loss.detach()))
if __name__=="__main__": smoke()
