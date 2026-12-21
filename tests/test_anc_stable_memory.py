import torch
from agi_ai.anc_stable_memory import stable_memory_step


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
                        torch.autograd.grad(expected.square().sum(), (s,k,v,b,w,a))):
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
