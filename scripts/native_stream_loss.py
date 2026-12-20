import time

import torch
from native_uncertainty_lm import LM
from native_uncertainty_stream import stream
from torch.nn.functional import cross_entropy
from torch.utils.checkpoint import checkpoint


def objective(m,x,chunk,scalar):
    state=None;parts=[]
    def block(z,target,st):
        y,st=stream(m,z,st)
        return cross_entropy(y.flatten(0,1),target.reshape(-1),reduction='sum'),st
    for z,target in zip(x[:,:-1].split(chunk,1),x[:,1:].split(chunk,1)):
        if scalar:
            y,state=checkpoint(block,z,target,state,use_reentrant=False)
        else:
            y,state=checkpoint(lambda z,st:stream(m,z,st),z,state,use_reentrant=False)
        parts.append(y)
    if scalar:return torch.stack(parts).sum()/x[:,1:].numel()
    return cross_entropy(torch.cat(parts,1).flatten(0,1),x[:,1:].reshape(-1))
def measure(m,x,chunk,scalar):
    m.zero_grad(set_to_none=True);saved=0
    def pack(t):
        nonlocal saved
        saved+=t.numel()*t.element_size()
        return t
    start=time.perf_counter()
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        loss=objective(m,x,chunk,scalar);loss.backward()
    g=torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in m.parameters()])
    assert torch.isfinite(g).all()
    return loss.detach(),g,saved,time.perf_counter()-start
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for adaptive in (False,True):
            torch.manual_seed(seed);m=LM(adaptive)
            x=torch.randint(256,(2,130))
            for chunk in (8,16,32,64):
                a,g,s,t=measure(m,x,chunk,False)
                b,h,u,v=measure(m,x,chunk,True)
                torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(g,h,atol=1e-4,rtol=1e-3)
                print({'seed': seed,'adaptive': adaptive,'chunk': chunk,'saved_bytes': s,'scalar_bytes': u,'seconds': t,'scalar_seconds': v,'error': float((g-h).norm()/g.norm().clamp_min(1e-12))},flush=True)
if __name__=='__main__':main()
