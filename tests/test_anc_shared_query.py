import copy
import pytest
import torch
from agi_ai.anc_scalable import ScalableANC
from scripts.anc_native_recall import shared_query_logits

@pytest.mark.parametrize("seed", [17,29,43])
@pytest.mark.parametrize("q", [2,4,16])
@pytest.mark.parametrize("memory", [0,4])
def test_shared_query_gradient(seed,q,memory):
    torch.manual_seed(seed)
    model = ScalableANC(16,2,4,memory).double().use_serial_adjoint()
    other = copy.deepcopy(model)
    prefix = torch.randint(0,128,(2,33))
    query = torch.randint(0,128,(2,q,1))
    x = torch.cat((prefix[:,None,:].expand(-1,q,-1),query),-1).flatten(0,1)
    y = torch.randint(0,256,(2*q,))
    a = model(x)[0][:,-1]
    b = shared_query_logits(other,x,q)
    torch.testing.assert_close(a,b,atol=1e-9,rtol=0)
    torch.nn.functional.cross_entropy(a,y).backward()
    torch.nn.functional.cross_entropy(b,y).backward()
    for (name,p),(other_name,r) in zip(model.named_parameters(),other.named_parameters(),strict=True):
        assert name == other_name
        torch.testing.assert_close(p.grad,r.grad,atol=1e-9,rtol=0,msg=name)
