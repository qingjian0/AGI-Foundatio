import copy

import pytest
import torch

from agi_ai.anc_scalable import ANCBlock


@pytest.mark.parametrize("batch,length", [(1,1),(3,17),(2,65)])
def test_recurrent_reference(batch,length):
    torch.manual_seed(17)
    m=ANCBlock(24,8).double()
    ref=copy.deepcopy(m)
    x=torch.randn(batch,length,24,dtype=torch.double,requires_grad=True)
    z=x.detach().clone().requires_grad_()
    h=torch.randn(batch,3,8,dtype=torch.double,requires_grad=True)
    hr=h.detach().clone().requires_grad_()
    y,(end,_)=m(x,(h,None))
    u=ref.input(ref.norm(z)).reshape(batch,length,3,8)
    rows=[]
    state=hr
    for token in u.unbind(1):
        state=torch.tanh(token+torch.einsum("gij,bgj->bgi",ref.recurrent,state))
        rows.append(state)
    expected=z+ref.output(torch.stack(rows,1).reshape(batch,length,24))
    torch.testing.assert_close(y,expected,atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(end,state,atol=1e-10,rtol=1e-10)
    (y.square().sum()+end.square().sum()).backward()
    (expected.square().sum()+state.square().sum()).backward()
    for a,b in zip([x,h,*m.parameters()],[z,hr,*ref.parameters()], strict=True):
        torch.testing.assert_close(a.grad,b.grad,atol=1e-9,rtol=1e-9)
