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


@pytest.mark.parametrize("seed", [17,29,43])
@pytest.mark.parametrize("length", [7,33,129])
def test_diagonal_chunked_full_model(seed,length):
    torch.manual_seed(seed)
    serial = ScalableANC(16,2,4,4).double()
    for block in serial.blocks:
        block.memory.diagonal_memory = True
    chunked = copy.deepcopy(serial)
    for block in chunked.blocks:
        block.memory.diagonal_chunked = True
        block.memory.chunk_size = 16
    tokens = torch.randint(0,256,(2,length))
    a, sa = serial(tokens)
    b, sb = chunked(tokens)
    torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-9)
    for left,right in zip(sa,sb,strict=True):
        for u,v in zip(left,right,strict=True):
            torch.testing.assert_close(u,v,atol=1e-9,rtol=1e-9)
    (a.square().mean()+sum(v.square().mean() for layer in sa for v in layer)).backward()
    (b.square().mean()+sum(v.square().mean() for layer in sb for v in layer)).backward()
    for (name,p),(other,q) in zip(serial.named_parameters(),chunked.named_parameters(),strict=True):
        assert name == other
        torch.testing.assert_close(p.grad,q.grad,atol=1e-8,rtol=1e-8,msg=name)
