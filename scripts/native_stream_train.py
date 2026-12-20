import copy

import torch
from native_uncertainty_lm import LM
from native_uncertainty_stream import stream
from torch.nn.functional import cross_entropy


def detach(s):
    if isinstance(s,torch.Tensor):return s.detach()
    if isinstance(s,tuple):return tuple(map(detach,s))
    if isinstance(s,list):return list(map(detach,s))
    return s
def main():
    torch.set_num_threads(1)
    for adaptive in (False,True):
        torch.manual_seed(17)
        m=LM(adaptive);n=copy.deepcopy(m)
        x=torch.randint(256,(2,34))
        target=x[:,1:].reshape(-1)
        cross_entropy(m(x[:,:-1])[0].flatten(0,1),target).backward()
        state=None;parts=[]
        for z in x[:,:-1].split(7,1):
            y,state=stream(n,z,state);parts.append(y)
        cross_entropy(torch.cat(parts,1).flatten(0,1),target).backward()
        for a,b in zip(m.parameters(),n.parameters()):
            if a.grad is None:assert b.grad is None
            else:torch.testing.assert_close(a.grad,b.grad,atol=1e-4,rtol=1e-3)
        opt=torch.optim.AdamW(n.parameters(),lr=.001)
        state=None
        x=torch.randint(256,(2,129))
        for i in range(0,128,16):
            opt.zero_grad()
            y,state=stream(n,x[:,i:i+16],state)
            loss=cross_entropy(y.flatten(0,1),x[:,i+1:i+17].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(n.parameters(),1.,error_if_nonfinite=True)
            opt.step();state=detach(state)
        print({'adaptive': adaptive,'gradient_equivalence': True,'updates': 8,'offset': state[0]},flush=True)
if __name__=='__main__':main()
