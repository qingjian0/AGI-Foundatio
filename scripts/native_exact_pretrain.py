import argparse
import hashlib
import math
import time
from pathlib import Path

import torch
from native_stream_loss import objective
from native_uncertainty_lm import LM


def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--length',type=int,default=128)
    p.add_argument('--chunk',type=int,default=32)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    assert min(a.steps,a.length,a.chunk,a.batch)>0
    raw=a.corpus.read_bytes()
    x=torch.tensor(list(raw),dtype=torch.long)
    cut=len(x)*9//10
    train,val=x[:cut],x[cut:]
    assert len(val)>a.length
    print({'corpus_sha256': hashlib.sha256(raw).hexdigest(),'bytes': len(raw)},flush=True)
    dev=torch.device(a.device)
    cuda=dev.type=='cuda'
    torch.set_num_threads(1)
    def batch(data,g):
        i=torch.randint(len(data)-a.length,(a.batch,),generator=g)
        return data[i[:,None]+torch.arange(a.length+1)].to(dev)
    for seed in (17,29,43):
        for adaptive in (False,True):
            for scalar in (False,True):
                torch.manual_seed(seed)
                m=LM(adaptive).to(dev)
                opt=torch.optim.AdamW(m.parameters(),lr=.002)
                g=torch.Generator().manual_seed(seed+100)
                if cuda:
                    torch.cuda.synchronize(dev)
                    torch.cuda.reset_peak_memory_stats(dev)
                start=time.perf_counter()
                for step in range(a.steps):
                    z=batch(train,g)
                    opt.zero_grad(set_to_none=True)
                    loss=objective(m,z,a.chunk,scalar)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                if cuda:torch.cuda.synchronize(dev)
                elapsed=time.perf_counter()-start
                peak=torch.cuda.max_memory_allocated(dev) if cuda else None
                reserved=torch.cuda.max_memory_reserved(dev) if cuda else None
                m.eval()
                with torch.no_grad():
                    g=torch.Generator().manual_seed(999)
                    losses=[]
                    for _ in range(16):
                        z=batch(val,g)
                        y,_=m(z[:,:-1])
                        losses.append(float(torch.nn.functional.cross_entropy(y.flatten(0,1),z[:,1:].reshape(-1))))
                print({'seed': seed,'adaptive': adaptive,'scalar': scalar,'bpb': sum(losses)/len(losses)/math.log(2),'bytes_per_second': a.steps*a.batch*a.length/elapsed,'peak_allocated': peak,'peak_reserved': reserved,'seconds': elapsed},flush=True)
                del opt,m
if __name__=='__main__':main()
