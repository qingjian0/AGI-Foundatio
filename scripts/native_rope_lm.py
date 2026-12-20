"""Rotary local attention candidate with unchanged recurrent memory."""
import torch
from native_lm_bounded import BoundedBlock, BoundedLM
from native_rope import rope
from native_rope import smoke as rope_smoke
from native_window_attention import local


class RotaryBlock(BoundedBlock):
    def forward(self,x):
        z=self.norm(x)
        m,_,aux=self.mem(z)
        q,k,v=self.qkv(z).chunk(3,-1)
        a=local(rope(q),rope(k),v,self.window)
        x=x+self.out(torch.cat((m,a),-1))
        return x+self.ff(x),aux

class RotaryLM(BoundedLM):
    def __init__(self,d=32,layers=2,vocab=256,window=16):
        super().__init__(d,layers,vocab,window)
        self.blocks=torch.nn.ModuleList(RotaryBlock(d,window) for _ in range(layers))

def smoke():
    torch.set_num_threads(1)
    rope_smoke()
    torch.manual_seed(17)
    m=RotaryLM()
    x=torch.randint(256,(2,65))
    y,a=m(x)
    torch.testing.assert_close(y[:,:17],m(x[:,:17])[0],atol=5e-5,rtol=5e-5)
    (y.square().mean()+.01*a).backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())
    print("PASS rotary unified LM")
if __name__=="__main__":
    smoke()
