"""Matched streams, FP32. Lazy sign routing vs dense quadratic lift at similar state cost."""
import json
import time

import torch
from torch.nn.functional import normalize, one_hot


def run(seed, n, dtype):
    gen = torch.Generator().manual_seed(seed + 100*n)
    batch, d = 64, 32
    keys = normalize(torch.randn(batch, n, d, generator=gen, dtype=torch.double), dim=-1).to(dtype)
    target = torch.randint(32, (batch, n), generator=gen)
    rows = torch.arange(batch)
    events = [(keys[:, j], target[:, j].clone()) for j in range(n)]
    for _ in range(16):
        order = torch.rand(batch, n//2, generator=gen).argsort(1)
        for idx in order.T:
            target[rows, idx] = (target[rows, idx] + torch.randint(1, 32, (batch,), generator=gen)) % 32
            events.append((keys[rows, idx], target[rows, idx]))

    def trial(width, banks):
        slots = {}
        def encode(x):
            if width > d:
                x = normalize(torch.cat([x, 4*x[..., :width-d].square()], -1), dim=-1)
            route = (x[..., 0] > 0).long() if banks > 1 else torch.zeros_like(x[..., 0], dtype=torch.long)
            if banks == 4:
                route += 2*(x[..., 1] > 0).long()
            return x, route

        start = time.perf_counter()
        for key, value in events:
            x, route = encode(key)
            for bank in range(banks):
                r = rows[route == bank]
                if not len(r):
                    continue
                if bank not in slots:
                    slots[bank] = (torch.zeros(batch, width, 32),
                                   torch.eye(width).repeat(batch, 1, 1) / 1e-5)
                state, inv = slots[bank]
                k = x[r, :, None]
                u = inv[r] @ k
                z = k.mT @ u
                assert (z > 0).all()
                inv[r] -= (u @ u.mT) / (1 + z)
                state[r] += (u/z) @ (one_hot(value[r], 32)[:, None] - k.mT @ state[r])
        elapsed = time.perf_counter() - start
        x, route = encode(keys)
        logits = torch.zeros(batch, n, 32)
        for bank, (state, inv) in slots.items():
            assert torch.isfinite(state).all() and torch.isfinite(inv).all()
            logits += (x @ state) * (route == bank).unsqueeze(-1)
        ok = logits.argmax(-1) == target
        overloaded = one_hot(route, banks).sum(1).amax(1) > width
        print(json.dumps({"seed": seed, "n": n, "width": width, "banks": banks,
              "bytes_per_stream": sum(t.numel()*t.element_size() for pair in slots.values() for t in pair)//batch,
              "us": 1e6*elapsed/len(events)/batch, "hot": int(ok[:, :n//2].sum()),
              "cold": int(ok[:, n//2:].sum()), "perfect": int(ok.all(1).sum()),
              "overloaded": int(overloaded.sum()), "failed_fit": int((~ok.all(1) & ~overloaded).sum())}), flush=True)

    for w, b in [(32,1), (32,2), (48,1), (32,4)]:
        trial(w,b)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for n in (48,64):
            run(seed, n, torch.float32)
