"""Online normalized inverse-covariance writes. Only the evaluator holds a key table."""
import json

import torch
from torch.nn.functional import normalize, one_hot


def run(seed, n, dtype):
    gen = torch.Generator().manual_seed(seed + 100*n)
    batch, d = 64, 32
    keys = normalize(torch.randn(batch, n, d, generator=gen, dtype=torch.double), dim=-1).to(dtype)
    target = torch.randint(32, (batch, n), generator=gen)
    rows = torch.arange(batch)
    methods = {"delta": None, "ridge": .01, "tight": .00001}
    state = {m: torch.zeros(batch, d, 32, dtype=dtype) for m in methods}
    eye = torch.eye(d, dtype=dtype).expand(batch, d, d)
    inv = {m: eye / r for m, r in methods.items() if r}
    worst = dict.fromkeys(methods, 0.)

    def write(k, value):
        v = one_hot(value, 32).to(dtype)
        for m, s in state.items():
            direction = k
            if m in inv:
                p = inv[m]
                u = p @ k
                z = k.mT @ u
                assert (z > 0).all()
                direction = u / z
                inv[m] = p - (u @ u.mT) / (1 + z)
            s.add_(direction @ (v[:, None] - k.mT @ s))
            err = (k.mT @ s - v[:, None]).abs().max().item()
            worst[m] = max(worst[m], err)

    for j in range(n):
        write(keys[:, j, :, None], target[:, j])
    for t in range(1, 17):
        order = torch.rand(batch, n//2, generator=gen).argsort(1)
        for idx in order.T:
            target[rows, idx] = (target[rows, idx] + torch.randint(1, 32, (batch,), generator=gen)) % 32
            write(keys[rows, idx].unsqueeze(-1), target[rows, idx])
        if t in (1, 16):
            for m, s in state.items():
                assert torch.isfinite(s).all()
                ok = (keys @ s).argmax(-1) == target
                print(json.dumps({"seed": seed, "n": n, "dtype": str(dtype), "mode": m, "t": t,
                    "hot": int(ok[:, :n//2].sum()), "cold": int(ok[:, n//2:].sum()),
                    "perfect": int(ok.all(1).sum()), "error": worst[m]}), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for seed in (17, 29, 43):
        for n in (16, 32, 48):
            for dtype in (torch.float64, torch.float32):
                run(seed, n, dtype)
