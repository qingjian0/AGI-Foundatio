import time

import torch
from native_uncertainty_lm import LM
from native_uncertainty_stream import stream
from torch.nn.functional import cosine_similarity, cross_entropy


def gradient(m,x,k):
    m.zero_grad(set_to_none=True)
    cut=x.size(1)-1-k
    state=None
    start=time.perf_counter()
    if cut:
        with torch.no_grad():
            for z in x[:,:cut].split(16,1):
                _,state=stream(m,z,state)
    y,_=stream(m,x[:,cut:-1],state)
    loss=cross_entropy(y[:,-8:].flatten(0,1),x[:,-8:].reshape(-1))
    loss.backward()
    g=torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in m.parameters()])
    assert torch.isfinite(g).all()
    return g,time.perf_counter()-start
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for adaptive in (False,True):
            torch.manual_seed(seed)
            m=LM(adaptive)
            x=torch.randint(256,(2,129))
            ref,_=gradient(m,x,128)
            for k in (8,16,32,64,128):
                g,seconds=gradient(m,x,k)
                err=float((g-ref).norm()/ref.norm().clamp_min(1e-12))
                cos=float(cosine_similarity(g,ref,dim=0))
                if k==128:assert err<1e-6
                print({'seed': seed,'adaptive': adaptive,'horizon': k,'error': err,'cosine': cos,'seconds': seconds},flush=True)
if __name__=='__main__':main()
