import pytest
import torch

from agi_ai.anc_block_scan import block_upper


@pytest.mark.parametrize("seed",[17,29,43])
@pytest.mark.parametrize("length",[1,17,129,1025])
@pytest.mark.parametrize("block",[1,2,4,8])
def test_block_upper(seed,length,block):
    rng=torch.Generator().manual_seed(seed)
    a=torch.rand(2,length,2,8,8,generator=rng,dtype=torch.float64)
    a=.9*a/a.sum(-1,keepdim=True)
    b=torch.rand(2,length,2,8,generator=rng,dtype=torch.float64)
    p=torch.zeros_like(b[:,0])
    out=[]
    for at,bt in zip(a.unbind(1),b.unbind(1), strict=True):
        p=bt+(at@p.unsqueeze(-1)).squeeze(-1)
        out.append(p)
    exact=torch.stack(out,1)
    upper=torch.full_like(b,10.)
    for _ in range(3):
        refined=block_upper(a,b,upper,block)
        assert torch.isfinite(refined).all()
        assert (refined>=exact-1e-12).all()
        assert (refined<=upper+1e-12).all()
        upper=refined
    if block==8:
        torch.testing.assert_close(upper,exact,rtol=1e-12,atol=1e-12)
