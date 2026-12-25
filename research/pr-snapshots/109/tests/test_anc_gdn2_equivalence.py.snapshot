"""Independent compatibility oracle for FLA GDN2 recurrence.
Reference: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gdn2/chunk.py
No upstream code copied; no fused kernel performance claim.
"""
import pytest
import torch
from agi_ai.anc_stable_memory import stable_memory_step

@pytest.mark.parametrize("seed",[17,29,53])
def test_scalar_erase_equivalence(seed):
    torch.manual_seed(seed)
    s,k,v,b,w,d=[torch.randn(*shape,dtype=torch.float64,requires_grad=True) for shape in [(2,8,6),(2,8),(2,6),(2,1),(2,6),(2,8)]]
    inputs=(s,k,v,b,w,d)
    actual=stable_memory_step(*inputs)
    key=torch.nn.functional.normalize(k,dim=-1)
    eye=torch.eye(8,dtype=s.dtype)
    erase=key.unsqueeze(-1)*(b.sigmoid()*key).unsqueeze(-2)
    expected=(eye-erase)@(d.sigmoid().unsqueeze(-1)*s)+key.unsqueeze(-1)*(w.sigmoid()*v).unsqueeze(-2)
    torch.testing.assert_close(actual,expected,atol=1e-10,rtol=1e-10)
    a=torch.autograd.grad(actual.square().sum(),inputs)
    z=torch.autograd.grad(expected.square().sum(),inputs)
    for x,y in zip(a,z):
        torch.testing.assert_close(x,y,atol=1e-10,rtol=1e-10)
