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


def affine_prefix_linear(q, r):
    """Work-efficient pair reduction and recursive prefix expansion.

    O(T) arithmetic work, O(log T) parallel depth, no rounding enclosure.
    """
    if q.shape != r.shape or r.ndim < 2 or r.shape[1] == 0:
        raise ValueError("matching nonempty time-axis tensors required")
    n = r.shape[1]
    if n == 1:
        return r
    m = n // 2
    qa, qb = q[:, :2*m:2], q[:, 1:2*m:2]
    ra, rb = r[:, :2*m:2], r[:, 1:2*m:2]
    odd = affine_prefix_linear(qb*qa, rb+qb*ra)
    prior = torch.cat((torch.zeros_like(odd[:, :1]), odd), dim=1)
    even = r[:, ::2] + q[:, ::2]*prior[:, : (n+1)//2]
    out = torch.stack((even[:, :m], odd), dim=2).flatten(1, 2)
    return torch.cat((out, even[:, m:]), dim=1) if n % 2 else out
