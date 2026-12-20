import time

import torch
from native_rls_lm import RLSLM
from native_rope_lm import RotaryLM
from torch.nn.functional import cross_entropy


def batch(g,b,n):
    k=torch.rand(b,32,generator=g).argsort(-1)[:,:n]+1
    v=torch.randint(33,65,(b,n),generator=g)
    j=torch.randint(n,(b,1),generator=g)
    x=torch.cat((torch.stack((k,v),-1).flatten(1),torch.zeros(b,1,dtype=torch.long),k.gather(1,j)),1)
    return x,v.gather(1,j).flatten()
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for cls in (RLSLM,RotaryLM):
            torch.manual_seed(seed)
            m=cls(window=4)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed+100)
            start=time.perf_counter()
            for step in range(300):
                x,y=batch(g,4,4)
                opt.zero_grad()
                z,a=m(x)
                loss=cross_entropy(z[:,-1],y)+.01*a
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
            elapsed=time.perf_counter()-start
            m.eval()
            with torch.no_grad():
                for n in (4,8,16):
                    x,y=batch(torch.Generator().manual_seed(999),64,n)
                    z,_=m(x)
                    print({"seed": seed,"model": cls.__name__,"n": n,"params": sum(p.numel() for p in m.parameters()),"accuracy": float((z[:,-1].argmax(-1)==y).float().mean()),"nll": float(cross_entropy(z[:,-1],y)),"seconds": elapsed},flush=True)
if __name__=="__main__": main()
