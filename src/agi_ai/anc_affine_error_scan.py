"""Inclusive affine prefix scan for real-arithmetic error propagation."""
import torch


def affine_prefix(q, r):
    """Compute e[t] = q[t]*e[t-1]+r[t], e[-1]=0, along axis 1.

    Hillis-Steele scan: logarithmic parallel depth, O(T log T) work.
    Floating-point rounding is not certified by this implementation.
    """
    if q.shape != r.shape or r.ndim < 2 or r.shape[1] == 0:
        raise ValueError("matching nonempty time-axis tensors required")
    a, b = q, r
    step = 1
    while step < r.shape[1]:
        a, b = (
            torch.cat((a[:, :step], a[:, step:] * a[:, :-step]), dim=1),
            torch.cat((b[:, :step], b[:, step:] + a[:, step:] * b[:, :-step]), dim=1),
        )
        step *= 2
    return b
