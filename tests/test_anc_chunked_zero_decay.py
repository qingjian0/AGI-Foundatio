import pytest
import torch

from agi_ai.anc_chunked_memory import chunked_memory_scan


@pytest.mark.parametrize("block", [1, 4, 16])
def test_zero_decay(block):
    torch.manual_seed(42)
    k,q,d,w,b = [torch.rand(2,9,n,dtype=torch.double) for n in (4,4,4,3,1)]
    k = torch.nn.functional.normalize(k,dim=-1)
    d[:,2,0] = 0
    d[:,5,:] = 0
    initial = torch.randn(2,4,3,dtype=torch.double)
    args = [x.requires_grad_() for x in (k,q,d,w,b,initial)]
    state = initial
    rows = []
    for K,Q,D,W,B in zip(*(x.unbind(1) for x in args[:5]), strict=True):
        state = state * D.unsqueeze(-1)
        read = torch.einsum("bk,bkv->bv",K,state)
        state = state + K.unsqueeze(-1)*(W-B*read).unsqueeze(-2)
        rows.append(torch.einsum("bk,bkv->bv",Q,state))
    ref = torch.stack(rows,1),state
    out = chunked_memory_scan(*args,block=block)
    for x,y in zip(ref,out, strict=True):
        torch.testing.assert_close(x,y,atol=1e-10,rtol=1e-10)
    ga = torch.autograd.grad(sum(x.square().sum() for x in ref),args)
    gb = torch.autograd.grad(sum(x.square().sum() for x in out),args)
    for x,y in zip(ga,gb, strict=True):
        torch.testing.assert_close(x,y,atol=1e-9,rtol=1e-9)
