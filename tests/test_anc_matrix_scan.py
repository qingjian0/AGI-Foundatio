import pytest
import torch

from agi_ai.anc_matrix_scan import matrix_prefix


@pytest.mark.parametrize("seed",[17,29,43])
@pytest.mark.parametrize("length",[1,2,3,17,64,129,1025,4097])
def test_matrix_prefix(seed,length):
    rng=torch.Generator().manual_seed(seed)
    a=torch.rand(2,length,2,4,4,generator=rng,dtype=torch.float64)
    a=0.95*a/a.sum(-1,keepdim=True)
    b=torch.randn(2,length,2,4,generator=rng,dtype=torch.float64)
    p=torch.zeros_like(b[:,0])
    out=[]
    for at,bt in zip(a.unbind(1),b.unbind(1), strict=True):
        p=bt+(at@p.unsqueeze(-1)).squeeze(-1)
        out.append(p)
    torch.testing.assert_close(matrix_prefix(a,b),torch.stack(out,1),rtol=1e-12,atol=1e-12)
