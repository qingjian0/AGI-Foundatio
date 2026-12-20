import math
import time

import torch
from native_patch_core import PatchLM
from torch.nn.functional import cross_entropy


def batch(g,b,t):
    a=torch.randint(32,96,(b,1),generator=g)
    c=torch.randint(1,8,(b,1),generator=g)
    i=torch.arange(t)
    return (a+c*(i//8)+i%8)%64+32
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for threshold,cap in ((0.,8),(7.,8),(9.,2),(9.,4),(9.,8)):
            torch.manual_seed(seed)
            m=PatchLM(threshold=threshold,max_patch=cap)
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            g=torch.Generator().manual_seed(seed+100)
            start=time.monotonic()
            for _ in range(300):
                x=batch(g,8,65)
                y,a,_,_=m(x[:,:-1])
                target=x[:,1:].flatten()
                loss=cross_entropy(y.flatten(0,1),target)+.1*cross_entropy(a.flatten(0,1),target)
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            elapsed=time.monotonic()-start
            with torch.no_grad():
                x=batch(torch.Generator().manual_seed(999),128,129)
                y,a,_,c=m(x[:,:-1])
                print({'seed': seed,'threshold': threshold,'cap': cap,'bpb': float(cross_entropy(y.flatten(0,1),x[:,1:].flatten()))/math.log(2),'rate': c/y.shape[0]/y.shape[1],'seconds': elapsed,'params': sum(p.numel() for p in m.parameters())},flush=True)
if __name__=='__main__':main()
