import pytest
import torch

from agi_ai.anc_rls_memory import rls_scan


@pytest.mark.parametrize("seed",[17,29,43])
@pytest.mark.parametrize("length",[1,17,65])
def test_rls_exact(seed,length):
    rng=torch.Generator().manual_seed(seed)
    k,v,q=[torch.randn(2,length,d,generator=rng,dtype=torch.float64).requires_grad_() for d in (8,5,8)]
    reads,(m,p)=rls_scan(k,v,q)
    eye=torch.eye(8,dtype=k.dtype)*0.1
    ref=[]
    for t in range(1,length+1):
        a=k[:,:t]
        c=eye+a.transpose(-1,-2)@a
        exact=torch.linalg.solve(c,a.transpose(-1,-2)@v[:,:t])
        ref.append((q[:,t-1:t]@exact).squeeze(1))
    expected=torch.stack(ref,1)
    torch.testing.assert_close(reads,expected,atol=1e-9,rtol=0)
    torch.testing.assert_close(m,exact,atol=1e-9,rtol=0)
    torch.testing.assert_close(p,torch.linalg.inv(c),atol=1e-9,rtol=0)
    assert torch.linalg.eigvalsh(p).min()>0
    ga=torch.autograd.grad(reads.square().sum(),(k,v,q),retain_graph=True)
    gb=torch.autograd.grad(expected.square().sum(),(k,v,q))
    for a,b in zip(ga,gb,strict=True):
        torch.testing.assert_close(a,b,atol=1e-9,rtol=0)
    cut=length//2
    first,state=rls_scan(k[:,:cut],v[:,:cut],q[:,:cut])
    second,state=rls_scan(k[:,cut:],v[:,cut:],q[:,cut:],state)
    torch.testing.assert_close(torch.cat((first,second),1),reads,atol=1e-9,rtol=0)
    for a,b in zip(state,(m,p),strict=True):
        torch.testing.assert_close(a,b,atol=1e-9,rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32,torch.float64])
@pytest.mark.parametrize("ridge", [0.1,1.0])
@pytest.mark.parametrize("noise", [0.0,1e-4,0.1])
def test_rls_correlated_long_stream(dtype,ridge,noise):
    rng=torch.Generator().manual_seed(71)
    base=torch.randn(2,1,8,generator=rng,dtype=dtype)
    k=base+noise*torch.randn(2,1024,8,generator=rng,dtype=dtype)
    v=torch.randn(2,1024,5,generator=rng,dtype=dtype)
    q=torch.randn(2,1024,8,generator=rng,dtype=dtype)
    reads,(m,p)=rls_scan(k,v,q,ridge=ridge)
    a=k.double()
    c=ridge*torch.eye(8,dtype=torch.float64)+a.transpose(-1,-2)@a
    expected=torch.linalg.solve(c,a.transpose(-1,-2)@v.double())
    inverse=torch.linalg.inv(c)
    if noise == 0:
        key=a[:,0]
        n=a.shape[1]
        denominator=ridge+n*key.square().sum(-1)
        expected=key.unsqueeze(-1)*v.double().sum(1).unsqueeze(-2)/denominator[:,None,None]
        inverse=(torch.eye(8,dtype=torch.float64)-n*key.unsqueeze(-1)*key.unsqueeze(-2)/denominator[:,None,None])/ridge
        print('direct inverse reference discrepancy', (inverse-torch.linalg.inv(c)).abs().max().item())
    assert torch.isfinite(reads).all()
    assert torch.linalg.eigvalsh(p.double()).min()>0
    tol=2e-3 if dtype==torch.float32 else 1e-9
    torch.testing.assert_close(m.double(),expected,atol=tol,rtol=0)
    torch.testing.assert_close(p.double(),inverse,atol=tol,rtol=0)
    expected_read=(q[:,-1:].double()@expected).squeeze(1)
    torch.testing.assert_close(reads[:,-1].double(),expected_read,atol=tol,rtol=0)


@pytest.mark.parametrize("seed",[17,29,43])
@pytest.mark.parametrize("noise",[0.0,1e-3,1e-2])
def test_rls_correlated_final_read_and_gradient(seed,noise):
    length=257
    rng=torch.Generator().manual_seed(seed)
    base=torch.randn(2,1,8,generator=rng,dtype=torch.float64)
    k=(base+noise*torch.randn(2,length,8,generator=rng,dtype=torch.float64)).requires_grad_()
    v=torch.randn(2,length,5,generator=rng,dtype=torch.float64,requires_grad=True)
    q=torch.randn(2,length,8,generator=rng,dtype=torch.float64,requires_grad=True)

    reads,(memory,precision)=rls_scan(k,v,q,ridge=0.1)
    gram=0.1*torch.eye(8,dtype=torch.float64)+k.transpose(-1,-2)@k
    reference_memory=torch.linalg.solve(gram,k.transpose(-1,-2)@v)
    reference_read=(q[:,-1:]@reference_memory).squeeze(1)
    actual_read=reads[:,-1]

    torch.testing.assert_close(memory,reference_memory,atol=1e-9,rtol=0)
    torch.testing.assert_close(actual_read,reference_read,atol=1e-9,rtol=0)
    assert torch.isfinite(precision).all()
    assert torch.linalg.eigvalsh(precision).min()>0

    # Carry the exact sufficient state across irregular chunk boundaries.
    chunks=[]
    carried=None
    for start,stop in ((0,31),(31,129),(129,length)):
        part,carried=rls_scan(k[:,start:stop],v[:,start:stop],q[:,start:stop],
                              state=carried,ridge=0.1)
        chunks.append(part)
    chunked_reads=torch.cat(chunks,dim=1)
    chunked_memory,chunked_precision=carried
    torch.testing.assert_close(chunked_reads,reads,atol=1e-12,rtol=0)
    torch.testing.assert_close(chunked_memory,memory,atol=1e-12,rtol=0)
    torch.testing.assert_close(chunked_precision,precision,atol=1e-12,rtol=0)

    actual_loss=memory.square().sum()+actual_read.square().sum()
    chunked_loss=chunked_memory.square().sum()+chunked_reads[:,-1].square().sum()
    reference_loss=reference_memory.square().sum()+reference_read.square().sum()
    actual_grads=torch.autograd.grad(actual_loss,(k,v,q),retain_graph=True)
    chunked_grads=torch.autograd.grad(chunked_loss,(k,v,q),retain_graph=True)
    reference_grads=torch.autograd.grad(reference_loss,(k,v,q))
    for actual,chunked,reference in zip(actual_grads,chunked_grads,reference_grads,strict=True):
        torch.testing.assert_close(actual,chunked,atol=1e-12,rtol=0)
        torch.testing.assert_close(actual,reference,atol=5e-9,rtol=1e-8)


@pytest.mark.parametrize("seed",[17,29,43])
@pytest.mark.parametrize("length",[7,33])
def test_integrated_rls_stream(seed,length):
    from agi_ai.anc_scalable import ScalableANC
    torch.manual_seed(seed)
    model=ScalableANC(16,2,4,4).double().use_serial_adjoint()
    for block in model.blocks:
        block.memory.rls_memory=True
    x=torch.randint(0,256,(2,length))
    full,state=model(x)
    first,s=model(x[:,:3])
    second,end=model(x[:,3:],s)
    torch.testing.assert_close(torch.cat((first,second),1),full,atol=1e-9,rtol=0)
    for a,b in zip(state,end, strict=True):
        for u,v in zip(a,b, strict=True):
            torch.testing.assert_close(u,v,atol=1e-9,rtol=0)
    params=tuple(model.parameters())
    g=torch.autograd.grad(full.square().mean(),params)
    h=torch.autograd.grad(torch.cat((first,second),1).square().mean(),params)
    for a,b in zip(g,h, strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a,b,atol=1e-9,rtol=0)


@pytest.mark.parametrize("seed",[17,29,43])
@pytest.mark.parametrize("queries",[2,4,16])
def test_rls_shared_prefix(seed,queries):
    from agi_ai.anc_scalable import ScalableANC
    from scripts.anc_native_recall import shared_query_logits
    torch.manual_seed(seed)
    model=ScalableANC(16,2,4,4).double().use_serial_adjoint()
    for block in model.blocks:
        block.memory.rls_memory=True
    prefix=torch.randint(0,256,(2,1,33)).expand(-1,queries,-1)
    x=torch.cat((prefix,torch.randint(0,256,(2,queries,1))),-1).flatten(0,1)
    a=model(x)[0][:,-1]
    b=shared_query_logits(model,x,queries)
    torch.testing.assert_close(a,b,atol=1e-9,rtol=0)
    params=tuple(model.parameters())
    ga=torch.autograd.grad(a.square().mean(),params)
    gb=torch.autograd.grad(b.square().mean(),params)
    for u,v in zip(ga,gb, strict=True):
        torch.testing.assert_close(u,v,atol=1e-9,rtol=0)


@pytest.mark.parametrize("seed",[17,29,43])
def test_rls_random_boundaries(seed):
    from agi_ai.anc_stable_memory import StableMemory
    torch.manual_seed(seed)
    model=StableMemory(16,8,5).double()
    model.rls_memory=True
    x=torch.randn(2,65,16,dtype=torch.float64,requires_grad=True)
    y,state=model(x)
    boundaries=sorted(torch.randperm(64)[:12].add(1).tolist())
    parts=[]
    s=None
    start=0
    for stop in [0,*boundaries,65,65]:
        z,s=model(x[:,start:stop],s)
        parts.append(z)
        start=stop
    joined=torch.cat(parts,1)
    torch.testing.assert_close(joined,y,atol=1e-9,rtol=0)
    torch.testing.assert_close(s,state,atol=1e-9,rtol=0)
    params=(x,*model.parameters())
    for a,b in zip(torch.autograd.grad(y.square().mean(),params),torch.autograd.grad(joined.square().mean(),params), strict=True):
        torch.testing.assert_close(a,b,atol=1e-9,rtol=0)


@pytest.mark.parametrize("seed",[17,29,43])
@pytest.mark.parametrize("backend",["affine","chunked"])
def test_residual_backend_parity(seed,backend):
    import copy

    from agi_ai.anc_stable_memory import StableMemory
    torch.manual_seed(seed)
    a=StableMemory(16,8,5).double()
    a.residual_write=True
    b=copy.deepcopy(a)
    b.parallel_scan=backend=="affine"
    b.chunked_scan=backend=="chunked"
    b.chunk_size=4
    x=torch.randn(2,33,16,dtype=torch.float64,requires_grad=True)
    s=torch.randn(2,8,5,dtype=torch.float64,requires_grad=True)
    y,u=a(x,s)
    z,v=b(x,s)
    torch.testing.assert_close(y,z,atol=1e-9,rtol=0)
    torch.testing.assert_close(u,v,atol=1e-9,rtol=0)
    ga=torch.autograd.grad(y.square().mean()+u.square().mean(),(x,s,*a.parameters()))
    gb=torch.autograd.grad(z.square().mean()+v.square().mean(),(x,s,*b.parameters()))
    for p,q in zip(ga,gb, strict=True):
        torch.testing.assert_close(p,q,atol=1e-9,rtol=0)

@pytest.mark.parametrize("seed", [17,29,43])
@pytest.mark.parametrize("length", [1,33,129])
def test_diagonal_ridge_reference(seed,length):
    from agi_ai.anc_rls_memory import diagonal_ridge_scan
    torch.manual_seed(seed)
    k = torch.randn(2,length,8,dtype=torch.float64,requires_grad=True)
    v = torch.randn(2,length,5,dtype=torch.float64,requires_grad=True)
    q = torch.randn(2,length,8,dtype=torch.float64,requires_grad=True)
    a,state = diagonal_ridge_scan(k,v,q)
    d = .1+k.square().cumsum(1)
    h = (k.unsqueeze(-1)*v.unsqueeze(-2)).cumsum(1)
    b = ((q/d).unsqueeze(-2) @ h).squeeze(-2)
    torch.testing.assert_close(a,b,atol=1e-10,rtol=0)
    for x,y in zip(torch.autograd.grad(a.square().sum(),(k,v,q)),torch.autograd.grad(b.square().sum(),(k,v,q)),strict=True):
        torch.testing.assert_close(x,y,atol=1e-9,rtol=0)
    split=length//2
    first,mid=diagonal_ridge_scan(k[:,:split],v[:,:split],q[:,:split])
    last,end=diagonal_ridge_scan(k[:,split:],v[:,split:],q[:,split:],mid)
    torch.testing.assert_close(torch.cat((first,last),1),a,atol=1e-10,rtol=0)
    for x,y in zip(state,end,strict=True):
        torch.testing.assert_close(x,y,atol=1e-10,rtol=0)

@pytest.mark.parametrize("seed", [17,29,43])
@pytest.mark.parametrize("length", [1,33,129])
def test_diagonal_chunk_parity(seed,length):
    from agi_ai.anc_rls_memory import diagonal_ridge_chunk, diagonal_ridge_scan
    torch.manual_seed(seed)
    k,v,q = [torch.randn(2,length,d,dtype=torch.float64,requires_grad=True) for d in (8,5,8)]
    h = torch.randn(2,8,5,dtype=torch.float64,requires_grad=True)
    d = torch.rand(2,8,dtype=torch.float64,requires_grad=True)+.1
    a,sa = diagonal_ridge_scan(k,v,q,(h,d))
    chunks=[]
    sb=(h,d)
    for start in range(0,length,16):
        b,sb=diagonal_ridge_chunk(k[:,start:start+16],v[:,start:start+16],q[:,start:start+16],sb)
        chunks.append(b)
    b=torch.cat(chunks,1)
    torch.testing.assert_close(a,b,atol=1e-10,rtol=0)
    for x,y in zip(sa,sb,strict=True):
        torch.testing.assert_close(x,y,atol=1e-10,rtol=0)
    la=a.square().sum()+sum(x.square().sum() for x in sa)
    lb=b.square().sum()+sum(x.square().sum() for x in sb)
    for x,y in zip(torch.autograd.grad(la,(k,v,q,h,d)),torch.autograd.grad(lb,(k,v,q,h,d)),strict=True):
        torch.testing.assert_close(x,y,atol=1e-8,rtol=1e-10)
