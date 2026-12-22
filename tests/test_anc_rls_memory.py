import pytest
import torch
from agi_ai.anc_rls_memory import rls_scan

@pytest.mark.parametrize("seed",[17,29,43])
@pytest.mark.parametrize("length",[1,17,65])
def test_rls_exact(seed,length):
    rng=torch.Generator().manual_seed(seed)
    k,v,q=[torch.randn(2,length,d,generator=rng,dtype=torch.float64).requires_grad_() for d in (8,5,8)]
    reads,(m,p)=rls_scan(k,v,q)
    eye=torch.eye(8,dtype=k.dtype)*0.1
    ref=[]
    for t in range(1,length+1):
        a=k[:,:t]
        c=eye+a.transpose(-1,-2)@a
        exact=torch.linalg.solve(c,a.transpose(-1,-2)@v[:,:t])
        ref.append((q[:,t-1:t]@exact).squeeze(1))
    expected=torch.stack(ref,1)
    torch.testing.assert_close(reads,expected,atol=1e-9,rtol=0)
    torch.testing.assert_close(m,exact,atol=1e-9,rtol=0)
    torch.testing.assert_close(p,torch.linalg.inv(c),atol=1e-9,rtol=0)
    assert torch.linalg.eigvalsh(p).min()>0
    ga=torch.autograd.grad(reads.square().sum(),(k,v,q),retain_graph=True)
    gb=torch.autograd.grad(expected.square().sum(),(k,v,q))
    for a,b in zip(ga,gb,strict=True):
        torch.testing.assert_close(a,b,atol=1e-9,rtol=0)
    cut=length//2
    first,state=rls_scan(k[:,:cut],v[:,:cut],q[:,:cut])
    second,state=rls_scan(k[:,cut:],v[:,cut:],q[:,cut:],state)
    torch.testing.assert_close(torch.cat((first,second),1),reads,atol=1e-9,rtol=0)
    for a,b in zip(state,(m,p),strict=True):
        torch.testing.assert_close(a,b,atol=1e-9,rtol=0)
