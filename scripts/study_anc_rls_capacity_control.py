"""Controlled associative-memory capacity diagnostic; no training claim."""
import json

import torch


def evaluate(seed, n, d=32):
    rng = torch.Generator().manual_seed(seed)
    k = torch.nn.functional.normalize(torch.randn(n, d, generator=rng, dtype=torch.float64), dim=-1)
    v = torch.eye(n, dtype=k.dtype)
    delta = torch.zeros(d, n, dtype=k.dtype)
    rls = delta.clone()
    p = torch.eye(d, dtype=k.dtype) * 100
    for key, value in zip(k, v):
        delta += torch.outer(key, value - key @ delta)
        pk = p @ key
        gain = pk / (1 + key @ pk)
        rls += torch.outer(gain, value - key @ rls)
        p -= torch.outer(gain, pk)
    ridge = torch.linalg.solve(k.T @ k + 0.01 * torch.eye(d, dtype=k.dtype), k.T @ v)
    torch.testing.assert_close(rls, ridge, atol=1e-9, rtol=1e-9)
    return {name: (k @ m).argmax(-1).eq(torch.arange(n)).double().mean().item() for name, m in [('delta', delta), ('rls', rls), ('ridge', ridge)]}


if __name__ == '__main__':
    torch.set_num_threads(1)
    report = {}
    for n in (8, 16, 32, 64, 128, 256):
        rows = [evaluate(seed, n) for seed in (17, 29, 53, 71, 101)]
        report[n] = {name: sum(row[name] for row in rows) / len(rows) for name in rows[0]}
    print(json.dumps(report, indent=2))
