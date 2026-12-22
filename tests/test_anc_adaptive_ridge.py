import copy
import torch
import pytest
from agi_ai.anc_adaptive_ridge import AdaptiveRidgeMemory, discounted_ridge_step
from agi_ai.anc_adaptive_ridge_model import AdaptiveRidgeANC
from agi_ai.anc_stable_memory import StableMemory


def test_ridge_invariant_endpoint_and_overwrite():
    dtype=torch.float64
    eye=torch.eye(2,dtype=dtype).unsqueeze(0)
    alpha=.1
    key=torch.tensor([[1.,0.]],dtype=dtype)
    other=torch.tensor([[0.,1.]],dtype=dtype)
    weight=torch.ones((1,1),dtype=dtype)
    u=torch.tensor([[1.]],dtype=dtype)
    a0=alpha*eye
    b0=torch.zeros((1,2,1),dtype=dtype)
    for decay in (.9,.98,1.0):
        d=torch.tensor([[decay]],dtype=dtype)
        a,b=a0,b0
        for i in range(80):
            a,b=discounted_ridge_step(a,b,key,u,weight,d,alpha)
        assert torch.linalg.eigvalsh(a).min() >= alpha-1e-12
        if decay==1:
            torch.testing.assert_close(a,a0+80*key[...,None]*key[:,None,:])
            torch.testing.assert_close(b,80*key[...,None]*u[:,None,:])
        for i in range(20):
            a,b=discounted_ridge_step(a,b,other,u,weight,d,alpha)
        read=torch.linalg.solve(a,b)[0,:,0]
        assert read[0]>0 and read[1]>0
        for i in range(8):
            a,b=discounted_ridge_step(a,b,key,-u,weight,d,alpha)
        score=torch.linalg.solve(a,b)[0,0,0]
        if decay==.9:
            assert score<0
        if decay==.98:
            assert score>0


def test_ridge_control_and_gradient():
    torch.manual_seed(17)
    layer=AdaptiveRidgeMemory(16,4,4).double()
    fixed=copy.deepcopy(layer)
    fixed.fixed_decay=True
    assert sum(p.numel() for p in layer.parameters())==sum(p.numel() for p in StableMemory(16,4,4).parameters())
    x=torch.randn(2,11,16,dtype=torch.float64)
    y,state=layer(x)
    ref,ref_state=fixed(x)
    # Initialization originally created fp32 bias before converting to double.
    torch.testing.assert_close(y,ref,atol=1e-8,rtol=1e-7)
    for a,b in zip(state,ref_state):
        torch.testing.assert_close(a,b,atol=1e-8,rtol=1e-7)
    y.square().mean().backward()
    assert torch.isfinite(layer.project.weight.grad).all()
    assert layer.project.weight.grad[8:12].abs().sum()>0
    assert torch.linalg.eigvalsh(state[0]).min()>=layer.alpha-1e-12
    empty,s=layer(x[:,:0],state)
    assert empty.shape==x[:,:0].shape and s[0] is state[0] and s[1] is state[1]
    invalid=state[0].clone()
    invalid[0,0,0]=float("nan")
    with pytest.raises(ValueError):
        layer(x,(invalid,state[1]))


def test_full_model_chunk_state_and_gradients():
    torch.manual_seed(29)
    model=AdaptiveRidgeANC(width=16,layers=2,group_dim=4,memory_dim=4).double()
    other=copy.deepcopy(model)
    x=torch.randint(0,256,(2,11))
    full,s1=model(x)
    first,s=other(x[:,:4])
    second,s2=other(x[:,4:],s)
    chunk=torch.cat((first,second),1)
    torch.testing.assert_close(full,chunk,atol=1e-9,rtol=1e-9)
    for (h1,(a1,b1)),(h2,(a2,b2)) in zip(s1,s2):
        for a,b in ((h1,h2),(a1,a2),(b1,b2)):
            torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-9)
    full.square().mean().backward()
    chunk.square().mean().backward()
    for a,b in zip(model.parameters(),other.parameters(),strict=True):
        assert a.grad is not None and b.grad is not None
        assert torch.isfinite(a.grad).all()
        torch.testing.assert_close(a.grad,b.grad,atol=1e-9,rtol=1e-9)
