"""Calibrate one scalar split per stream on initial keys only, freeze before replay."""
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

    noise = normalize(torch.randn(keys.shape, generator=gen), dim=-1)

    def trial(mode):
        width, banks = 32, 2
        slots = {}
        start = time.perf_counter()
        axis = torch.zeros(batch, dtype=torch.long)
        threshold = torch.zeros(batch)
        if mode != "sign":
            values, indices = keys.sort(dim=1)
            mid = n//2
            gaps = values[:,mid] - values[:,mid-1]
            if mode == "margin":
                axis = gaps.argmax(1)
            elif mode == "condition":
                # Choose the split with the best worst-bank singular value.
                scores = []
                for j in range(d):
                    groups = keys[rows[:,None], indices[:,:,j]].reshape(batch,2,mid,d)
                    scores.append(torch.linalg.svdvals(groups)[...,-1].amin(1))
                axis = torch.stack(scores,1).argmax(1)
            threshold = ((values[:,mid] + values[:,mid-1])*.5)[rows,axis]
        def encode(x):
            if x.ndim == 2:
                return x, (x[rows,axis] > threshold).long()
            return x, (x[rows,:,axis] > threshold[:,None]).long()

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
        _, original = encode(keys)
        load = one_hot(original, banks).sum(1).amax(1)
        if mode != "sign":
            assert (load == n//2).all()
        for eps in (0., .01, .05):
            x, route = encode(normalize(keys + eps*noise, dim=-1) if eps else keys)
            logits = torch.zeros(batch,n,32)
            for bank, (state, inv) in slots.items():
                assert torch.isfinite(state).all() and torch.isfinite(inv).all()
                logits += (x @ state) * (route == bank).unsqueeze(-1)
            ok = logits.argmax(-1) == target
            print(json.dumps({"seed": seed,"n": n,"mode": mode,"eps": eps,
                  "us": 1e6*elapsed/len(events)/batch, "flips": int((route != original).sum()),
                  "hits": int(ok.sum()), "perfect": int(ok.all(1).sum()),
                  "overloaded": int((load > width).sum())}), flush=True)

    for mode in ("sign","median","margin","condition"):
        trial(mode)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for n in (48,64):
            run(seed, n, torch.float32)
