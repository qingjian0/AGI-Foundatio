import copy

import torch
from native_mtp import MultiTokenLM
from torch.nn import functional as F


def backward_sequential(m,tokens,weight=.3):
    x,a=m.features(tokens[:,:-1])
    z=x.detach().requires_grad_(True)
    heads=[None,*m.heads]
    count=min(len(heads),tokens.size(1)-1)
    total=0.
    for i,head in enumerate(heads[:count],1):
        n=tokens.size(1)-i
        h=z[:,:n] if head is None else head(z[:,:n])
        y=h@m.emb.weight.T
        loss=F.cross_entropy(y.flatten(0,1),tokens[:,i:].flatten())
        loss=loss*(1. if i==1 else weight/max(1,count-1))
        total+=float(loss.detach())
        loss.backward()
        del loss,y,h
    torch.autograd.backward((x,a),(z.grad,torch.full_like(a,.01)))
    return total+.01*float(a.detach())

def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=MultiTokenLM()
    n=copy.deepcopy(m)
    t=torch.randint(256,(2,33))
    loss=m.objective(t)
    loss.backward()
    v=backward_sequential(n,t)
    assert abs(float(loss.detach())-v)<1e-5
    for (name,p),(other,q) in zip(m.named_parameters(),n.named_parameters()):
        assert name==other
        if p.grad is None:
            assert q.grad is None
        else:
            torch.testing.assert_close(p.grad,q.grad,atol=3e-5,rtol=3e-4,msg=name)
    print("PASS sequential MTP gradient equivalence",v)
if __name__=="__main__":
    smoke()
