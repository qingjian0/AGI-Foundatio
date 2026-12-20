import argparse
import hashlib
import math
import time
from pathlib import Path

import torch
from native_bound_rls_compete import BoundRLS
from native_rls_lm import RLSLM
from torch.nn.functional import cross_entropy


def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus')
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--length',type=int,default=64)
    a=p.parse_args()
    raw=Path(a.corpus).read_bytes()
    assert len(raw)>=10000
    data=torch.tensor(list(raw),dtype=torch.long)
    train,valid=data[:int(len(data)*.9)],data[int(len(data)*.9):]
    print({'sha256': hashlib.sha256(raw).hexdigest(),'train': len(train),'valid': len(valid)},flush=True)
    torch.set_num_threads(1)
    def sample(data,g):
        i=torch.randint(len(data)-a.length,(4,),generator=g)
        return data[i[:,None]+torch.arange(a.length+1)]
    for seed in (17,29,43):
        for shift in (False,True):
            torch.manual_seed(seed)
            m=RLSLM(d=32,vocab=256,window=16)
            for block in m.blocks: block.mem=BoundRLS(32,19,shift)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed+100)
            start=time.monotonic()
            for step in range(a.steps):
                x=sample(train,g)
                z=m(x[:,:-1])[0]
                loss=cross_entropy(z.flatten(0,1),x[:,1:].flatten())
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            elapsed=time.monotonic()-start
            m.eval()
            with torch.no_grad():
                g=torch.Generator().manual_seed(999)
                losses=[]
                for _ in range(32):
                    x=sample(valid,g)
                    losses.append(float(cross_entropy(m(x[:,:-1])[0].flatten(0,1),x[:,1:].flatten())))
            print({'seed': seed,'shift': shift,'params': sum(p.numel() for p in m.parameters()),'bpb': sum(losses)/len(losses)/math.log(2),'train_bytes': a.steps*4*a.length,'seconds': elapsed},flush=True)
if __name__=='__main__':main()
