import pytest
import torch

from agi_ai.anc_chunked_memory import chunked_memory_scan


def serial(k,q,d,w,b,s):
    out=[]
    for i in range(k.shape[1]):
        s=s*d[:,i,:,None]
        r=torch.einsum("bk,bkv->bv",k[:,i],s)
        s=s+k[:,i,:,None]*(w[:,i]-b[:,i]*r)[:,None,:]
        out.append(torch.einsum("bk,bkv->bv",q[:,i],s))
    return torch.stack(out,1),s

@pytest.mark.parametrize("seed",[17,29,53])
@pytest.mark.parametrize("block",[1,7,32])
@pytest.mark.parametrize("retention",[0.,1e-12,0.99])
def test_chunked_all_input_gradients(seed,block,retention):
    g=torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.randn(*shape,generator=g,dtype=torch.float64)
    k=torch.nn.functional.normalize(rand(2,19,8),dim=-1)
    q=torch.nn.functional.normalize(rand(2,19,8),dim=-1)
    d=torch.full_like(k,retention)
    w=rand(2,19,5)
    b=rand(2,19,1).sigmoid()
    s=rand(2,8,5)
    inputs=[x.requires_grad_() for x in (k,q,d,w,b,s)]
    a,z=serial(*inputs)
    c,t=chunked_memory_scan(*inputs,block=block)
    torch.testing.assert_close(a,c,atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(z,t,atol=1e-10,rtol=1e-10)
    ga=torch.autograd.grad(a.square().sum()+z.square().sum(),inputs)
    gc=torch.autograd.grad(c.square().sum()+t.square().sum(),inputs)
    for x,y in zip(ga,gc, strict=True):
        assert torch.isfinite(y).all()
        torch.testing.assert_close(x,y,atol=1e-9,rtol=1e-9)
