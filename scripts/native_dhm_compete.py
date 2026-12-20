import time

import torch
from native_decoupled_head import Memory
from native_mqar_compete import Attention, batch, logits
from native_rope import rope
from native_rope_lm import RotaryBlock, RotaryLM
from native_window_attention import local
from torch import nn


class Block(RotaryBlock):
    def __init__(self,d,heads,independent):
        super().__init__(d,16)
        self.mem=Memory(d,heads,independent)
    def forward(self,x):
        z=self.norm(x)
        m,_=self.mem(z)
        q,k,v=self.qkv(z).chunk(3,-1)
        a=local(rope(q),rope(k),v,self.window)
        x=x+self.out(torch.cat((m,a),-1))
        return x+self.ff(x),x.new_zeros(())

class LM(RotaryLM):
    def __init__(self,heads,independent):
        super().__init__(32,2,256,16)
        self.blocks=nn.ModuleList([Block(32,heads,independent) for _ in range(2)])

def main():
    torch.set_num_threads(1)
    target=sum(p.numel() for p in LM(4,True).parameters())
    width=min(range(16,65,2),key=lambda d:abs(sum(p.numel() for p in Attention(d).parameters())-target))
    for seed in (17,29,43):
        for mode in ("shared4","independent4","independent1","attention"):
            torch.manual_seed(seed)
            m=Attention(width) if mode=="attention" else LM(1 if mode=="independent1" else 4,mode!="shared4")
            g=torch.Generator().manual_seed(seed+100)
            x,_=batch(g,2,8)
            with torch.no_grad():
                torch.testing.assert_close(logits(m,x)[:,:8],logits(m,x[:,:9]),atol=5e-5,rtol=5e-5)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            start=time.perf_counter()
            for step in range(600):
                x,idx=batch(g,8,4 if step<200 else 8)
                y=logits(m,x)[:,idx]
                loss=nn.functional.cross_entropy(y.flatten(0,1),x[:,idx+1].flatten())
                opt.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            elapsed=time.perf_counter()-start
            with torch.no_grad():
                for n in (4,8,16,32):
                    x,idx=batch(torch.Generator().manual_seed(999),64,n)
                    y=logits(m,x)[:,idx]
                    ok=y.argmax(-1)==x[:,idx+1]
                    print({"seed": seed,"mode": mode,"n": n,"params": sum(p.numel() for p in m.parameters()),"accuracy": float(ok.float().mean()),"all_queries": float(ok.all(-1).float().mean()),"seconds": elapsed},flush=True)
if __name__=="__main__":main()
