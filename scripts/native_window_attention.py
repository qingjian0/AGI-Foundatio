"""O(TW) local attention reference with causal masking."""
import torch
from torch.nn import functional as F


def local(q,k,v,window):
    assert window>0
    T=q.size(1)
    offsets=torch.arange(window,device=q.device)
    ids=torch.arange(T,device=q.device)[:,None]-offsets
    valid=ids>=0
    ids=ids.clamp_min(0)
    keys,values=k[:,ids],v[:,ids]
    scores=(q[:,:,None,:]*keys).sum(-1)*q.size(-1)**-.5
    scores=scores.masked_fill(~valid,float("-inf"))
    return (scores.softmax(-1)[...,None]*values).sum(-2)

def smoke():
    torch.manual_seed(17)
    for T,W in ((1,16),(7,16),(65,16),(128,32)):
        q,k,v=[torch.randn(2,T,32,requires_grad=True) for _ in range(3)]
        t=torch.arange(T)
        delta=t[:,None]-t[None,:]
        ref=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],attn_mask=(delta>=0)&(delta<W)).squeeze(1)
        y=local(q,k,v,W)
        torch.testing.assert_close(y,ref,atol=2e-5,rtol=2e-5)
        g=torch.randn_like(y)
        a=torch.autograd.grad(y,(q,k,v),g)
        b=torch.autograd.grad(ref,(q,k,v),g)
        for x,z in zip(a,b):
            torch.testing.assert_close(x,z,atol=3e-5,rtol=3e-5)
    print("PASS bounded local attention forward and gradient equivalence")
if __name__=="__main__":
    torch.set_num_threads(1)
    smoke()
