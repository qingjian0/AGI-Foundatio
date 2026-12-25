"""CPU pilot: hidden linear functions, disjoint random task streams."""
import argparse
import json
import time

import torch

from agi_ai.genesis import Genesis


def batch(g, n=32):
    w = torch.randn(n, 4, 1, generator=g)
    x = torch.randn(n, 16, 4, generator=g)
    y = x @ w
    mask = torch.zeros_like(y, dtype=torch.bool)
    mask[:, :8] = True
    return x, y, mask


def checks():
    torch.manual_seed(0)
    model = Genesis()
    x, y, mask = batch(torch.Generator().manual_seed(1), 2)
    p, _ = model(x, y, mask)
    changed = y.clone()
    changed[:, 8:] += 100
    torch.testing.assert_close(p, model(x, changed, mask)[0])
    changed = y.clone()
    changed[:, 0] += 100
    torch.testing.assert_close(p[:, 0], model(x, changed, mask)[0][:, 0])
    a, st = model(x[:, :7], y[:, :7], mask[:, :7])
    b, _ = model(x[:, 7:], y[:, 7:], mask[:, 7:], st)
    torch.testing.assert_close(p, torch.cat((a, b), 1))
    p.square().mean().backward()
    assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)


def run(seed, local, steps):
    torch.manual_seed(seed)
    model = Genesis(local=local)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    g = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    for _ in range(steps):
        x, y, mask = batch(g)
        p, _ = model(x, y, mask)
        loss = (p[:, 8:] - y[:, 8:]).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        x, y, mask = batch(torch.Generator().manual_seed(100000 + seed), 256)
        p, _ = model(x, y, mask)
        mse = (p[:, 8:] - y[:, 8:]).square().mean().item()
        oracle = x[:, 8:] @ (torch.linalg.pinv(x[:, :8]) @ y[:, :8])
        oracle_mse = (oracle - y[:, 8:]).square().mean().item()
    return {"seed": seed, "local": local, "steps": steps, "mse": mse,
            "oracle_mse": oracle_mse, "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": time.perf_counter()-start}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checks()
    print(json.dumps({"checks": "passed", "results": [
        run(s, local, args.steps) for s in (17, 29, 43) for local in (False, True)
    ]}, indent=2))
