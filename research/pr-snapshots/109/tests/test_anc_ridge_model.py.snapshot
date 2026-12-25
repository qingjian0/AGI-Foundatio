import copy
import torch
from agi_ai.anc_ridge_model import RidgeANC

def test_ridge_model_streaming_gradient():
    torch.manual_seed(17)
    model=RidgeANC(width=16,layers=2,group_dim=4,memory_dim=4).double()
    other=copy.deepcopy(model)
    x=torch.randint(0,256,(2,9))
    full,_=model(x)
    first,s=other(x[:,:4])
    second,_=other(x[:,4:],s)
    chunk=torch.cat((first,second),1)
    torch.testing.assert_close(full,chunk,atol=1e-9,rtol=1e-9)
    full.square().mean().backward()
    chunk.square().mean().backward()
    for a,b in zip(model.parameters(),other.parameters()):
        assert a.grad is not None and b.grad is not None
        torch.testing.assert_close(a.grad,b.grad,atol=1e-9,rtol=1e-9)

def test_ridge_model_causal():
    torch.manual_seed(29)
    model=RidgeANC(width=16,layers=2,group_dim=4,memory_dim=4).double()
    x=torch.randint(0,256,(2,9))
    y=x.clone()
    y[:,5:]=(y[:,5:]+1)%256
    torch.testing.assert_close(model(x)[0][:,:5],model(y)[0][:,:5])
