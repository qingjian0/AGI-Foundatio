"""Regression tests for conservative ANC recurrence and adjoint error bounds."""
import torch

from agi_ai.anc_error_bounds import grouped_error_bounds


def test_noncontractive_transpose_returns_infinite_gradient_bound():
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
    assert torch.isinf(ed).all()
    assert torch.isinf(ew).all()
    assert torch.isinf(eh0).all()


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
