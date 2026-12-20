import argparse
import hashlib
import math
import time
from pathlib import Path

import torch
from native_uncertainty_lm import LM
from torch.nn.functional import cross_entropy


def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus');p.add_argument('--steps',type=int,default=300)
    a=p.parse_args();raw=Path(a.corpus).read_bytes()
    assert len(raw)>=10000
    print({'sha256': hashlib.sha256(raw).hexdigest(),'bytes': len(raw)})
    x=torch.tensor(list(raw),dtype=torch.long)
    train,val=x[:len(x)*9//10],x[len(x)*9//10:]
    torch.set_num_threads(1)
    def batch(data,g):
        i=torch.randint(len(data)-65,(4,),generator=g)
        return data[i[:,None]+torch.arange(65)]
    for seed in (17,29,43):
        for adaptive in (False,True):
            torch.manual_seed(seed)
            m=LM(adaptive);opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed+100)
            start=time.perf_counter()
            for _ in range(a.steps):
                z=batch(train,g);y,_=m(z[:,:-1])
                loss=cross_entropy(y.flatten(0,1),z[:,1:].flatten())
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            elapsed=time.perf_counter()-start
            m.eval()
            with torch.no_grad():
                g=torch.Generator().manual_seed(999)
                losses=[]
                for _ in range(32):
                    z=batch(val,g);y,_=m(z[:,:-1])
                    losses.append(float(cross_entropy(y.flatten(0,1),z[:,1:].flatten())))
            print({'seed': seed,'adaptive': adaptive,'bpb': sum(losses)/len(losses)/math.log(2),'seconds': elapsed,'parameters': sum(p.numel() for p in m.parameters()),'training_bytes': a.steps*256},flush=True)
if __name__=='__main__':main()
