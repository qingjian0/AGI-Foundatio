"""Matched synthetic overwrite benchmark for nonorthogonal Delta writes.

No learned features or language-model claim. Full and diagonal online
covariance accumulate every observed key; repeated writes therefore alter
the metric. Candidate selection is *not* based on the evaluation targets.
"""
from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np

ATOL = 1e-9
METHODS = ("delta", "diag", "full", "clip_1.05", "trust_1.05", "clip_1.2", "trust_1.2")


def normalize_write(w, k):
    return w / np.sum(w * k, axis=-1, keepdims=True)


def unconstrained(c, k):
    return normalize_write(np.linalg.solve(c, k[..., None])[..., 0], k)


def cost(c, u):
    return np.einsum("bi,bij,bj->b", u, c, u)


def clip_direction(full, k, gamma):
    """Convex interpolation in the tangent plane k^T z=0; beta is one."""
    z = full - k
    limit = np.sqrt(gamma**2 - 1)
    return k + z * np.minimum(1.0, limit / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-30))


def trust_direction(c, k, gamma):
    """Min u^T C u s.t. k^T u=1 and ||u|| <= gamma; beta is one.

    KKT: u(mu) = (C+mu I)^(-1) k / [k^T(C+mu I)^(-1) k].
    Select the smallest nonnegative mu that gives a feasible norm. Bisection
    uses an eigendecomposition so each candidate costs only elementwise work.
    """
    if gamma == 1:
        return k.copy()
    eigenvalues, eigenvectors = np.linalg.eigh(c)
    projections = np.einsum("bji,bj->bi", eigenvectors, k)

    def solve(mu):
        factors = projections / (eigenvalues + mu[:, None])
        return factors / np.sum(projections * factors, axis=-1, keepdims=True)

    def norms2(mu):
        return np.sum(solve(mu) ** 2, axis=-1)

    lo = np.zeros(len(k), dtype=k.dtype)
    active = norms2(lo) > gamma**2
    if not np.any(active):
        return np.einsum("bij,bj->bi", eigenvectors, solve(lo))
    hi = np.maximum(1.0, eigenvalues[:, -1])
    for _ in range(64):
        bad = norms2(hi) > gamma**2
        if not np.any(bad & active):
            break
        hi = np.where(bad & active, hi * 2, hi)
    else:
        raise AssertionError("failed to bracket feasible trust multiplier")
    for _ in range(40):
        mid = (lo + hi) / 2
        bad = norms2(mid) > gamma**2
        lo = np.where(bad & active, mid, lo)
        hi = np.where(~bad & active, mid, hi)
    mu = np.where(active, hi, 0.0)
    return np.einsum("bij,bj->bi", eigenvectors, solve(mu))


def direction(c, k, method):
    if method == "delta":
        return k
    if method == "diag":
        return normalize_write(k / np.diagonal(c, axis1=-2, axis2=-1), k)
    if method == "full":
        return unconstrained(c, k)
    kind, gamma = method.split("_")
    gamma = float(gamma)
    if kind == "clip":
        return clip_direction(unconstrained(c, k), k, gamma)
    if kind == "trust":
        return trust_direction(c, k, gamma)
    raise ValueError(method)


def read(k, s):
    return np.einsum("bd,bdv->bv", k, s)


def write(s, k, v, u):
    return s + u[..., None] * (v - read(k, s))[:, None, :]


def check_direction(c, k, u, method):
    np.testing.assert_allclose(np.sum(k * u, axis=-1), 1.0, rtol=0, atol=ATOL)
    # Exact Euclidean spectral norm of I-u k^T, with unit k and k^T u=1.
    z = u - k
    spec = np.sqrt(1 + np.sum(z*z, axis=-1))
    if method == "delta":
        np.testing.assert_allclose(spec, 1, rtol=0, atol=ATOL)
    if method.startswith(("clip_", "trust_")):
        gamma = float(method.split("_")[1])
        assert np.max(spec) <= gamma + ATOL
    # Diagonal candidate minimizes a different objective, so no C-cost claim.
    if method != "diag":
        assert np.all(cost(c, u) <= cost(c, k) + ATOL)
    if method.startswith("trust_"):
        gamma = float(method.split("_")[1])
        clipped = clip_direction(unconstrained(c, k), k, gamma)
        assert np.all(cost(c, u) <= cost(c, clipped) + ATOL)
    return float(spec.max())


def dataset(seed, rho, batch, n, d, vdim, edits):
    g = np.random.default_rng(seed)
    common = g.normal(size=(batch, 1, d))
    x = np.sqrt(rho) * common + np.sqrt(1-rho) * g.normal(size=(batch, n, d))
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    initial = g.normal(size=(batch, n, vdim))
    indices = g.integers(0, n//2, size=(batch, edits))
    updates = g.normal(size=(batch, edits, vdim))
    return x, initial, indices, updates


def check_order(x, initial, method, ridge):
    """Two counterfactual orders of distinct writes to the same current key."""
    b, n, d = x.shape
    k = x[:, 0]
    hist = x[:, 1:]
    c = hist.swapaxes(1, 2) @ hist + ridge * np.eye(d)
    c_after = c + k[..., None] * k[:, None, :]
    s0 = hist.swapaxes(1, 2) @ initial[:, 1:]
    a, bval = initial[:, 0], initial[:, 1]
    assert np.all(np.linalg.norm(a-bval, axis=-1) > 0)
    u, u2 = direction(c, k, method), direction(c_after, k, method)
    ab = write(write(s0, k, a, u), k, bval, u2)
    ba = write(write(s0, k, bval, u), k, a, u2)
    np.testing.assert_allclose(read(k, ab), bval, atol=ATOL, rtol=0)
    np.testing.assert_allclose(read(k, ba), a, atol=ATOL, rtol=0)
    # Independent SVD verification, not merely checking the bound formula.
    transition = np.eye(d) - u[..., None] * k[:, None, :]
    sv = np.linalg.svd(transition, compute_uv=False)[:, 0]
    np.testing.assert_allclose(sv, np.sqrt(1+np.sum((u-k)**2, axis=-1)), atol=ATOL, rtol=0)
    check_direction(c, k, u, method)
    check_direction(c_after, k, u2, method)


def run(seed, rho, arrays, method, ridge):
    x, initial, indices, updates = arrays
    b, n, d = x.shape
    edits = updates.shape[1]
    s = np.zeros((b, d, initial.shape[-1]), dtype=x.dtype)
    c = np.broadcast_to(ridge*np.eye(d), (b, d, d)).copy()
    target = initial.copy()
    rows = np.arange(b)
    peak = 1.0
    num_exact = 0
    max_error = 0.0
    t0 = perf_counter()
    for t in range(n+edits):
        ind = np.full(b, t) if t < n else indices[:, t-n]
        k = x[rows, ind]
        v = initial[rows, ind] if t < n else updates[:, t-n]
        target[rows, ind] = v
        u = direction(c, k, method)
        s = write(s, k, v, u)
        actual = read(k, s)
        np.testing.assert_allclose(actual, v, rtol=0, atol=ATOL)
        max_error = max(max_error, float(np.max(np.abs(actual-v))))
        num_exact += b
        peak = max(peak, check_direction(c, k, u, method))
        assert np.isfinite(s).all()
        c += k[..., None] * k[:, None, :]
    elapsed = perf_counter() - t0  # Includes assertion overhead; not production throughput.
    prediction = x @ s
    diff = (prediction-target) ** 2
    assert np.isfinite(diff).all()
    return dict(seed=seed, rho=rho, method=method, tables=b,
                current_key_checks=num_exact, max_current_error=max_error,
                all_mse=float(diff.mean()),
                untouched_mse=float(diff[:, n//2:].mean()),
                edited_set_mse=float(diff[:, :n//2].mean()),
                max_step_spectral_norm=peak,
                diagnostic_seconds_including_assertions=elapsed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--keys", type=int, default=24)
    p.add_argument("--key-dim", type=int, default=16)
    p.add_argument("--value-dim", type=int, default=8)
    p.add_argument("--edits", type=int, default=128)
    p.add_argument("--ridge", type=float, default=.1)
    p.add_argument("--seeds", type=int, nargs="+", default=[17,29,43])
    p.add_argument("--rhos", type=float, nargs="+", default=[0,.5,.9])
    a = p.parse_args()
    if a.keys < 4 or a.key_dim < 2 or min(a.batch,a.value_dim,a.edits) < 1 or a.ridge <= 0 or any(not 0 <= x < 1 for x in a.rhos):
        p.error("invalid configuration")
    result=[]
    for rho in a.rhos:
        for seed in a.seeds:
            arrays=dataset(seed,rho,a.batch,a.keys,a.key_dim,a.value_dim,a.edits)
            for method in METHODS:
                check_order(arrays[0], arrays[1], method, a.ridge)
                result.append(run(seed,rho,arrays,method,a.ridge))
    summary=[]
    for rho in a.rhos:
        for method in METHODS:
            group=[r for r in result if r["rho"]==rho and r["method"]==method]
            summary.append(dict(rho=rho,method=method,
                untouched_mse=float(np.mean([r["untouched_mse"] for r in group])),
                all_mse=float(np.mean([r["all_mse"] for r in group])),
                max_step_spectral_norm=max(r["max_step_spectral_norm"] for r in group)))
    print(json.dumps(dict(numpy=np.__version__,config=vars(a),
        passed=True, rows=result,summary=summary), indent=2))


if __name__ == "__main__":
    main()
