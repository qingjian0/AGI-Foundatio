"""Regression tests for conservative ANC recurrence and adjoint error bounds."""
import torch

from agi_ai.anc_error_bounds import grouped_error_bounds


def test_l1_adjoint_contracts_even_when_transpose_infinity_norm_is_one():
    # W is contractive in the forward infinity norm (max row sum = 0.5),
    # while W.T is not (max row sum = max column sum of W = 1).
    x = torch.zeros(1, 2, 1, 2, dtype=torch.float64)
    w = torch.tensor([[[0.5, 0.0], [0.5, 0.0]]], dtype=torch.float64)
    h0 = torch.zeros(1, 1, 2, dtype=torch.float64)
    h = torch.zeros_like(x)
    upstream = torch.zeros_like(x)
    dx = torch.zeros_like(x)

    eh, ed, ew, eh0 = grouped_error_bounds(x, w, h0, h, upstream, dx)

    assert torch.isfinite(eh).all()
    assert torch.isfinite(ed).all()
    assert torch.isfinite(ew).all()
    assert torch.isfinite(eh0).all()


def test_contractive_forward_and_transpose_keep_finite_bounds():
    x = torch.zeros(1, 2, 1, 2, dtype=torch.float64)
    w = torch.tensor([[[0.2, 0.0], [0.3, 0.0]]], dtype=torch.float64)
    h0 = torch.zeros(1, 1, 2, dtype=torch.float64)
    h = torch.zeros_like(x)
    upstream = torch.ones_like(x)
    dx = torch.ones_like(x)

    eh, ed, ew, eh0 = grouped_error_bounds(x, w, h0, h, upstream, dx)

    assert torch.isfinite(eh).all()
    assert torch.isfinite(ed).all()
    assert torch.isfinite(ew).all()
    assert torch.isfinite(eh0).all()


def test_bounds_against_exact_autograd():
    for seed in (17, 29, 43):
        rng = torch.Generator().manual_seed(seed)
        for scale in (0.2, 0.8, 0.98):
            w = torch.randn(2, 4, 4, generator=rng, dtype=torch.float64)
            w = (scale * w / w.abs().sum(-1).amax(-1)[:, None, None]).requires_grad_()
            x = torch.randn(2, 7, 2, 4, generator=rng, dtype=torch.float64).requires_grad_()
            h0 = torch.randn(2, 2, 4, generator=rng, dtype=torch.float64).requires_grad_()
            states = []
            prev = h0
            for xt in x.unbind(1):
                prev = torch.tanh(xt + torch.einsum("gij,bgj->bgi", w, prev))
                states.append(prev)
            exact = torch.stack(states, dim=1)
            g = torch.randn(exact.shape, generator=rng, dtype=torch.float64)
            dx, dw, dh0 = torch.autograd.grad((exact * g).sum(), (x, w, h0))
            h = (exact.detach() + 0.01).clamp(-1, 1)
            approx_dx = dx + 0.01
            eh, ed, ew, eh0 = grouped_error_bounds(x, w, h0, h, g, approx_dx)
            prev = torch.cat((h0[:, None], h[:, :-1]), dim=1)
            approx_dw = torch.einsum("btgi,btgj->gij", approx_dx, prev)
            approx_dh0 = torch.einsum("gji,bgj->bgi", w, approx_dx[:, 0])
            assert ((exact - h).abs().amax(dim=(1, 3)) <= eh + 1e-12).all()
            assert ((dx - approx_dx).abs().sum(-1).amax(1) <= ed + 1e-12).all()
            assert ((dw - approx_dw).abs().amax(dim=(1, 2)) <= ew + 1e-12).all()
            assert ((dh0 - approx_dh0).abs().sum(-1) <= eh0 + 1e-12).all()
