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

@pytest.mark.parametrize("seed", [17,29,43])
@pytest.mark.parametrize("kind", ["none","stable","stateless","residual","rls","diagonal"])
@torch.no_grad()
def test_exhaustive_prefix_reuse(seed,kind):
    from scripts.anc_native_recall import exhaustive_recall
    torch.manual_seed(seed)
    model = ScalableANC(16,2,4,0 if kind=="none" else 4).double().use_serial_adjoint().eval()
    for block in model.blocks:
        if block.memory is not None:
            block.memory.stateless_control = kind=="stateless"
            block.memory.residual_write = kind=="residual"
            block.memory.rls_memory = kind=="rls"
            block.memory.diagonal_memory = kind=="diagonal"
    rng = torch.Generator().manual_seed(90000+seed)
    facts, tables = 32, 3
    keys = torch.rand(tables,32,generator=rng).argsort(dim=1)+1
    values = torch.randint(64,96,(tables,facts),generator=rng)
    prefix = torch.cat((torch.stack((keys,values),-1).flatten(1),torch.full((tables,1),127)),1)
    _, state = model(prefix)
    saved = tuple(tuple(None if v is None else v.clone() for v in layer) for layer in state)
    hits = []
    for i in range(facts):
        a = model(torch.cat((prefix,keys[:,i:i+1]),1))[0][:,-1]
        b = model(keys[:,i:i+1],state)[0][:,-1]
        torch.testing.assert_close(a,b,atol=1e-9,rtol=0)
        hits.append(a.argmax(-1)==values[:,i])
    for layer, original in zip(state,saved,strict=True):
        for v,w in zip(layer,original,strict=True):
            if v is not None:
                assert torch.equal(v,w)
    hits = torch.stack(hits,1)
    result = exhaustive_recall(model,seed,facts,"cpu",tables)
    assert result["exhaustive_correct"] == int(hits.sum())
    assert result["perfect_tables"] == int(hits.all(1).sum())
    assert result["position_correct"] == hits.sum(0).tolist()
