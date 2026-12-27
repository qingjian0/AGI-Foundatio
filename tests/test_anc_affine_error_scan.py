import pytest
import torch

from agi_ai.anc_affine_error_scan import affine_prefix, affine_prefix_linear


@pytest.mark.parametrize("scan", [affine_prefix, affine_prefix_linear])
@pytest.mark.parametrize("seed", [17,29,43])
@pytest.mark.parametrize("length", [1,2,3,17,64,129,1025,4097])
def test_affine_prefix(scan,seed,length):
    rng = torch.Generator().manual_seed(seed)
    q = torch.rand(2,length,4,generator=rng,dtype=torch.float64)*1.1
    r = torch.rand(q.shape,generator=rng,dtype=q.dtype)
    e = torch.zeros_like(r[:,0])
    expected = []
    for a,b in zip(q.unbind(1),r.unbind(1), strict=True):
        e = a*e+b
        expected.append(e)
    torch.testing.assert_close(scan(q,r),torch.stack(expected,1),rtol=1e-12,atol=1e-12)
