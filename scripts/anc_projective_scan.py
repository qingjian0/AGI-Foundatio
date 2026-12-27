"""NumPy reference for projective recurrences with time on the first axis."""

import numpy as np


def normalize(m):
    scale = np.max(np.abs(m), axis=(-2, -1), keepdims=True)
    return m / np.maximum(scale, np.finfo(m.dtype).tiny)


def prefix_products(m):
    """Compose the later transformation on the left, rescaling each prefix."""
    products = normalize(m)
    stride = 1
    while stride < len(products):
        products[stride:] = normalize(products[stride:] @ products[:-stride])
        stride *= 2
    return products


def scan(m, h0):
    v = prefix_products(m) @ np.stack([h0, np.ones_like(h0)], axis=-1)[..., None]
    return v[..., 0, 0] / v[..., 1, 0]


def serial(m, h):
    out = []
    for a in m:
        h = (a[..., 0, 0] * h + a[..., 0, 1]) / (a[..., 1, 0] * h + a[..., 1, 1])
        out.append(h)
    return np.array(out)


if __name__ == "__main__":
    for dtype in (np.float32, np.float64):
        errors = []
        for seed in range(5):
            for n in (1, 17, 128, 1024, 8192):
                rng = np.random.default_rng(seed)
                m = rng.uniform(0.1, 1, (n, 8, 2, 2)).astype(dtype)
                h = rng.uniform(0.1, 1, 8).astype(dtype)
                err = float(np.max(np.abs(scan(m, h) - serial(m, h))))
                errors.append(err)
                assert err < (1e-5 if dtype == np.float32 else 1e-12), err
        print(dtype.__name__, len(errors), "PASS", max(errors))
