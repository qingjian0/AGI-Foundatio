import time

import torch
from native_uncertainty_lm import LM
from native_uncertainty_stream import stream
from torch.nn.functional import cross_entropy
from torch.utils.checkpoint import checkpoint


def forward(m,x,chunk,recompute):
    state=None;parts=[]
    for z in x.split(chunk,1):
        if recompute:
            y,state=checkpoint(lambda tokens,st:stream(m,tokens,st),z,state,use_reentrant=False)
        else:y,state=stream(m,z,state)
        parts.append(y)
    return torch.cat(parts,1)
def measure(m,x,chunk,recompute):
    m.zero_grad(set_to_none=True)
    saved=0
    def pack(t):
        nonlocal saved
        saved+=t.numel()*t.element_size()
        return t
    start=time.perf_counter()
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        y=forward(m,x[:,:-1],chunk,recompute)
        loss=cross_entropy(y.flatten(0,1),x[:,1:].reshape(-1))
        loss.backward()
    g=torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in m.parameters()])
    assert torch.isfinite(g).all()
    return y.detach(),g,saved,time.perf_counter()-start
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for adaptive in (False,True):
            torch.manual_seed(seed)
            m=LM(adaptive)
            x=torch.randint(256,(2,129))
            for chunk in (8,16,32,64):
                y,g,s,t=measure(m,x,chunk,False)
                yy,gg,ss,tt=measure(m,x,chunk,True)
                torch.testing.assert_close(y,yy,atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(g,gg,atol=1e-4,rtol=1e-3)
                print({'seed': seed,'adaptive': adaptive,'chunk': chunk,'saved_bytes': s,'checkpoint_bytes': ss,'seconds': t,'checkpoint_seconds': tt,'gradient_error': float((g-gg).norm()/g.norm().clamp_min(1e-12))},flush=True)
if __name__=='__main__':main()
