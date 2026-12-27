"""Compare signed Möbius updates with the shared projective prefix scan."""

import numpy as np

if __package__:
    from .anc_projective_scan import prefix_products
else:
    from anc_projective_scan import prefix_products


def scan(m):
    return prefix_products(m)


def trial(T, seed):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.2, 0.8, (T, 16))
    b = rng.uniform(-0.1, 0.1, (T, 16))
    c = rng.uniform(-0.1, 0.1, (T, 16))
    m = np.stack([a, b, c, np.ones_like(a)], -1).reshape(T, 16, 2, 2)
    h = rng.uniform(-1, 1, 16)
    h0 = h.copy()
    ref = []
    for i in range(T):
        h = (a[i] * h + b[i]) / (c[i] * h + 1)
        ref.append(h)
    p = scan(m)
    out = (p[..., 0, 0] * h0 + p[..., 0, 1]) / (p[..., 1, 0] * h0 + p[..., 1, 1])
    err = float(np.max(np.abs(out - ref)))
    assert err < 1e-12, err
    return err


if __name__ == "__main__":
    errors = [trial(t, s) for t in (1, 17, 128, 1024, 8192) for s in (17, 29, 47)]
    print({"cases": len(errors), "max_error": max(errors)})
