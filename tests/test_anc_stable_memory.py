import torch

from agi_ai.anc_stable_memory import StableMemory, stable_memory_step


def test_matrix_reference_and_gradients():
    for seed in (17, 29, 43):
        rng = torch.Generator().manual_seed(seed)
        s, k, v, b, w, a = [torch.randn(shape, generator=rng, dtype=torch.float64).requires_grad_()
                             for shape in ((2, 4, 3), (2, 4), (2, 3), (2, 1), (2, 3), (2, 4))]
        u = torch.nn.functional.normalize(k, dim=-1)
        mat = torch.eye(4, dtype=s.dtype) - b.sigmoid().unsqueeze(-1) * u.unsqueeze(-1) * u.unsqueeze(-2)
        expected = mat @ (a.sigmoid().unsqueeze(-1) * s) + u.unsqueeze(-1) * (w.sigmoid() * v).unsqueeze(-2)
        actual = stable_memory_step(s, k, v, b, w, a)
        torch.testing.assert_close(actual, expected)
        for x, y in zip(torch.autograd.grad(actual.square().sum(), (s,k,v,b,w,a)),
                        torch.autograd.grad(expected.square().sum(), (s,k,v,b,w,a)), strict=True):
            torch.testing.assert_close(x, y)


def test_no_write_nonexpansion():
    for seed in (17, 29, 43):
        rng = torch.Generator().manual_seed(seed)
        s = torch.randn(2, 8, 4, generator=rng, dtype=torch.float64)
        for _ in range(256):
            k = torch.randn(2, 8, generator=rng, dtype=s.dtype)
            b = torch.randn(2, 1, generator=rng, dtype=s.dtype)
            a = torch.full((2, 8), 12., dtype=s.dtype)
            v = torch.zeros(2, 4, dtype=s.dtype)
            new = stable_memory_step(s, k, v, b, v, a)
            assert (new.norm(dim=(-2,-1)) <= s.norm(dim=(-2,-1)) + 1e-12).all()
            s = new


def test_streaming_causality_and_gradients():
    torch.manual_seed(17)
    model = StableMemory(12, 5, 7).double()
    x = torch.randn(2, 19, 12, dtype=torch.float64, requires_grad=True)
    full, final = model(x)
    probe = torch.randn_like(full)
    params = (x, *model.parameters())
    reference = torch.autograd.grad((full * probe).sum() + final.square().sum(), params)
    for width in (1, 3, 8, 32):
        state = None
        outputs = []
        for chunk in x.split(width, dim=1):
            y, state = model(chunk, state)
            outputs.append(y)
        joined = torch.cat(outputs, dim=1)
        torch.testing.assert_close(joined, full)
        torch.testing.assert_close(state, final)
        grads = torch.autograd.grad((joined * probe).sum() + state.square().sum(), params)
        for a, b in zip(grads, reference, strict=True):
            torch.testing.assert_close(a, b)
    altered = x.detach().clone()
    altered[:, 9:] += 10
    torch.testing.assert_close(model(altered)[0][:, :9], full[:, :9])
    empty, carried = model(x[:, :0], final)
    assert empty.shape == (2, 0, 12)
    assert carried is final


def test_parameter_matched_stateless_control():
    import copy

    for seed in (17, 29, 43):
        torch.manual_seed(seed)
        full = StableMemory(12, 5, 7).double()
        control = copy.deepcopy(full)
        control.stateless_control = True
        x = torch.randn(2, 19, 12, dtype=torch.float64, requires_grad=True)
        initial = torch.randn(2, 5, 7, dtype=x.dtype)
        y, state = control(x, initial)
        isolated = torch.cat([full(token)[0] for token in x.split(1, dim=1)], dim=1)
        torch.testing.assert_close(y, isolated)
        torch.testing.assert_close(state, full(x[:, -1:])[1])
        torch.testing.assert_close(control(x)[0], y)
        assert sum(p.numel() for p in full.parameters()) == sum(
            p.numel() for p in control.parameters())
        grad = torch.autograd.grad(y[:, -1].square().sum(), x)[0]
        assert torch.count_nonzero(grad[:, :-1]) == 0
        assert torch.count_nonzero(grad[:, -1]) > 0
        historical = full(x)[0]
        assert not torch.allclose(historical[:, -1], y[:, -1])


def test_affine_memory_scan_gradient_parity():
    from agi_ai.anc_stable_memory import affine_memory_scan
    for seed in (17, 29, 43):
        rng = torch.Generator().manual_seed(seed)
        for length in (1, 3, 16, 33):
            args = [torch.randn(shape, generator=rng, dtype=torch.double).requires_grad_()
                    for shape in ((2,length,4),(2,length,4),(2,length,4),
                                  (2,length,3),(2,length,1),(2,4,3))]
            k,q,d,w,b,initial = args
            k,q = [torch.nn.functional.normalize(x, dim=-1) for x in (k,q)]
            d,b = d.sigmoid(),b.sigmoid()
            state = initial
            reads = []
            for t in range(length):
                kt,qt,dt,wt,bt = [x[:,t] for x in (k,q,d,w,b)]
                state = state * dt.unsqueeze(-1)
                residual = wt - bt * (kt.unsqueeze(-2) @ state).squeeze(-2)
                state = state + kt.unsqueeze(-1)*residual.unsqueeze(-2)
                reads.append((qt.unsqueeze(-2) @ state).squeeze(-2))
            ref = torch.stack(reads, dim=1)
            actual, final = affine_memory_scan(k,q,d,w,b,initial)
            torch.testing.assert_close(actual,ref,atol=1e-10,rtol=1e-9)
            torch.testing.assert_close(final,state,atol=1e-10,rtol=1e-9)
            expected = torch.autograd.grad(ref.square().sum()+state.square().sum(),args,retain_graph=True)
            obtained = torch.autograd.grad(actual.square().sum()+final.square().sum(),args)
            for x,y in zip(expected,obtained, strict=True):
                torch.testing.assert_close(x,y,atol=1e-10,rtol=1e-9)
