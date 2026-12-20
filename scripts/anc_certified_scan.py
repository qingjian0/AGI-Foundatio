"""Experimental grouped nonlinear recurrence with a posteriori error estimates.

NumPy FP64 reference only. Bounds are valid in real arithmetic; floating point
roundoff is not enclosed by directed interval arithmetic. Not a GPU kernel.
Shapes: x [T,B,G,D], w [T,B,G,D,D], h0 [B,G,D].
"""
from dataclasses import dataclass

import numpy as np


def mv(a, b):
    return np.einsum("...ij,...j->...i", a, b)


def affine_scan(a, b, h0):
    """Work-efficient inclusive affine prefix scan, preserving chronological order.

    Pair adjacent maps, recursively scan their composition, then reconstruct
    the missing even prefixes. O(T) map compositions and O(log T) levels.
    Only the original recurrence is changed in evaluation order, not semantics;
    floating-point regrouping is still subject to rounding/overflow.
    """
    n = len(b)
    if n == 0:
        return b.copy()
    if n == 1:
        return b + mv(a, h0)
    m = n // 2
    left, right = a[:2*m:2], a[1:2*m:2]
    paired = affine_scan(right @ left,
                         b[1:2*m:2] + mv(right, b[:2*m:2]), h0)
    out = np.empty_like(b)
    out[1:2*m:2] = paired
    out[0] = b[0] + mv(a[0], h0)
    out[2::2] = b[2::2] + mv(a[2::2], paired[:(n-1)//2])
    return out

def previous(h, h0):
    return np.concatenate((h0[None], h[:-1]), axis=0)


def serial(x, w, h0):
    h = np.empty_like(x)
    last = h0
    for t in range(len(x)):
        last = np.tanh(x[t] + mv(w[t], last))
        h[t] = last
    return h


def state_bound(x, w, h0, h, tol):
    """Global propagation plus local self-validating tube (real arithmetic)."""
    z = x + mv(w, previous(h, h0))
    residual = np.abs(np.tanh(z) - h)
    radius = np.full_like(h,tol)
    zero = np.zeros_like(h0)
    preactivation_radius = mv(np.abs(w),previous(radius,zero))
    d = np.maximum(np.abs(z)-preactivation_radius,0)
    exp = np.exp(-2*d)
    lipschitz = 4*exp/(1+exp)**2
    # A fixed candidate box is invariant if every coordinate fits inside it.
    tube_passes = np.all(residual+lipschitz*preactivation_radius <= radius)
    bound = affine_scan(np.abs(w),residual,zero)
    # Both actual and candidate states are within [-1,1].
    bound = np.minimum(np.where(np.isfinite(bound),bound,np.inf),1+np.abs(h))
    if tube_passes:
        bound = np.minimum(bound,radius)
    return bound


@dataclass
class Forward:
    h: np.ndarray
    error: np.ndarray
    accepted: bool
    iterations: int


def solve(x, w, h0, tol=1e-10, max_iter=8):
    """Attempt grouped Newton scan; fall back to identical serial recurrence."""
    if (x.ndim != 4 or not len(x) or w.shape != x.shape + (x.shape[-1],)
            or h0.shape != x.shape[1:]):
        raise ValueError("invalid shapes")
    if any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (x,w,h0)):
        raise ValueError("inputs must be finite float64")
    if not np.isfinite(tol) or tol < 0 or max_iter < 0:
        raise ValueError("invalid solver budget")
    h = np.tanh(x)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(max_iter + 1):
            bound = state_bound(x,w,h0,h,tol)
            if np.isfinite(bound).all() and np.max(bound) <= tol:
                return Forward(h,bound,True,k)
            if k == max_iter:
                break
            f = np.tanh(x + mv(w, previous(h,h0)))
            jac = (1-f*f)[...,None] * w
            delta = affine_scan(jac, f-h, np.zeros_like(h0))
            if not np.isfinite(delta).all():
                break
            h = np.clip(h+delta,-1,1)
    return Forward(serial(x,w,h0),np.zeros_like(x),False,k)


def serial_grad(h, w, h0, g):
    """Exact recurrence adjoint (to arithmetic precision), fixed upstream g."""
    dx = np.empty_like(h)
    a = np.zeros_like(h0)
    for t in range(len(h)-1,-1,-1):
        dx[t] = (1-h[t]*h[t])*(g[t]+a)
        a = mv(w[t].swapaxes(-1,-2),dx[t])
    dw = dx[..., :,None] * previous(h,h0)[...,None,:]
    return dx,dw,a


@dataclass
class Gradient:
    dx: np.ndarray
    dw: np.ndarray
    dh0: np.ndarray
    bounds: tuple
    accepted: bool


def adjoint(x,w,h0,g,forward,tol=1e-8):
    """Scan implicit recurrence adjoint; bound errors relative to serial h,g.

    g is fixed at the supplied values, not re-evaluated at the exact states.
    If the gradient estimate does not pass, replay the reference recurrence.
    """
    if g.shape != x.shape or g.dtype != np.float64 or not np.isfinite(g).all():
        raise ValueError("invalid upstream gradients")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("invalid gradient tolerance")
    h,e = forward.h,forward.error
    zero = np.zeros_like(h0)
    if forward.accepted:
        with np.errstate(over="ignore", invalid="ignore"):
            s = 1-h*h
            lo = np.maximum(np.abs(h)-e,0)
            hi = np.minimum(np.abs(h)+e,1)
            ds = np.maximum(np.abs(h*h-lo*lo),np.abs(h*h-hi*hi))
            u = 1-lo*lo
            wt = w.swapaxes(-1,-2)
            A = np.zeros_like(w)
            A[:-1] = wt[1:] * s[1:][...,None,:]
            lam = affine_scan(A[::-1],g[::-1],zero)[::-1]
            # lambda[t] = g[t]+W[t+1]^T diag(s[t+1]) lambda[t+1]
            absA = np.zeros_like(w)
            absA[:-1] = np.abs(wt[1:])
            next_lam = np.concatenate((lam[1:],zero[None]),axis=0)
            local = np.abs(g+mv(A,next_lam)-lam)
            local[:-1] += mv(absA[:-1],ds[1:]*np.abs(lam[1:]))
            absA[:-1] *= u[1:][...,None,:]
            el = affine_scan(absA[::-1],local[::-1],zero)[::-1]
            dx = s*lam
            ex = u*el + ds*np.abs(lam)
            hp,ep = previous(h,h0),previous(e,zero)
            dw = dx[..., :,None]*hp[...,None,:]
            ew = (ex[..., :,None]*(np.abs(hp)+ep)[...,None,:]
                  + np.abs(dx)[..., :,None]*ep[...,None,:])
            dh0 = mv(wt[0],dx[0])
            eh0 = mv(np.abs(wt[0]),ex[0])
            bounds = (ex,ew,eh0)
            if all(np.isfinite(b).all() and np.max(b)<=tol for b in bounds):
                return Gradient(dx,dw,dh0,bounds,True)
    dx,dw,dh0 = serial_grad(serial(x,w,h0),w,h0,g)
    return Gradient(dx,dw,dh0,tuple(np.zeros_like(a) for a in (dx,dw,dh0)),False)

