"""CPU pilot: hidden linear functions, disjoint random task streams."""
import argparse
import json
import time

import torch

from agi_ai.genesis import Genesis


def batch(g, n=32, family="linear"):
    w = torch.randn(n, 4, 1, generator=g)
    x = torch.randn(n, 16, 4, generator=g)
    if family == "mixed":
        selector = torch.rand(n, 1, 1, generator=g) > 0.5
        features = torch.where(selector, x, x.square() - 1)
    elif family == "composed":
        features = (x + x.square() - 1) / 3**0.5
    else:
        features = x if family == "linear" else x.square() - 1
    y = features @ w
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


def run(seed, local, steps, family="linear"):
    torch.manual_seed(seed)
    model = Genesis(local=local)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    g = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    for _ in range(steps):
        x, y, mask = batch(g, family=family)
        p, _ = model(x, y, mask)
        loss = (p[:, 8:] - y[:, 8:]).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        x, y, mask = batch(torch.Generator().manual_seed(100000 + seed), 256, family=family)
        p, _ = model(x, y, mask)
        mse = (p[:, 8:] - y[:, 8:]).square().mean().item()
        features = x if family == "linear" else x.square() - 1
        oracle = features[:, 8:] @ (torch.linalg.pinv(features[:, :8]) @ y[:, :8])
        oracle_mse = (oracle - y[:, 8:]).square().mean().item()
    return {"family": family, "seed": seed, "local": local, "steps": steps, "mse": mse,
            "oracle_mse": oracle_mse, "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": time.perf_counter()-start}


def recursive_baseline(seed):
    """Causal ridge/RLS baseline; no access to unobserved labels."""
    x, y, mask = batch(torch.Generator().manual_seed(100000 + seed), 256)
    x, y = x.double(), y.double()
    w = torch.zeros(256, 4, 1, dtype=x.dtype)
    cov = torch.eye(4, dtype=x.dtype).expand(256, -1, -1).clone() * 1e6
    predictions = []
    for i in range(x.shape[1]):
        q = x[:, i, :, None]
        pred = q.transpose(-1, -2) @ w
        predictions.append(pred.squeeze(-1))
        pq = cov @ q
        gain = pq / (1 + q.transpose(-1, -2) @ pq)
        observed = mask[:, i, :, None]
        residual = torch.where(observed, y[:, i, :, None] - pred, 0.0)
        w = w + gain * residual
        cov = torch.where(observed, cov - gain @ pq.transpose(-1, -2), cov)
    p = torch.stack(predictions, dim=1)
    mse = (p[:, 8:] - y[:, 8:]).square().mean().item()
    ridge = torch.linalg.solve(
        x[:, :8].transpose(-1, -2) @ x[:, :8] + 1e-6 * torch.eye(4, dtype=x.dtype),
        x[:, :8].transpose(-1, -2) @ y[:, :8],
    )
    torch.testing.assert_close(w, ridge, rtol=1e-7, atol=1e-7)
    return {"seed": seed, "mse": mse, "method": "causal_rls", "ridge": 1e-6}



def mixed_run(seed, local, steps, nonlinear=False):
    """Train one model on unlabeled mechanism families; hold out composition."""
    torch.manual_seed(seed)
    model = Genesis(local=local, nonlinear=nonlinear)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x, y, mask = batch(g, family="mixed")
        p, _ = model(x, y, mask)
        loss = (p[:, 8:] - y[:, 8:]).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    scores = {}
    with torch.no_grad():
        for family in ("linear", "quadratic", "composed"):
            x, y, mask = batch(torch.Generator().manual_seed(200000 + seed), 256, family)
            p, _ = model(x, y, mask)
            scores[family] = (p[:, 8:] - y[:, 8:]).square().mean().item()
    return {"seed": seed, "local": local, "nonlinear": nonlinear, "steps": steps,
            "parameters": sum(p.numel() for p in model.parameters()), "mse_by_family": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checks()
    print(json.dumps({"checks": "passed", "results": [
        run(s, local, args.steps, family)
        for family in ("linear", "quadratic") for s in (17, 29, 43) for local in (False, True)
    ], "mixed_results": [mixed_run(s, local, args.steps)
        for s in (17, 29, 43) for local in (False, True)],
        "nonlinear_results": [mixed_run(s, True, args.steps, nonlinear=True)
        for s in (17, 29, 43)], "recursive_baselines": [recursive_baseline(s) for s in (17, 29, 43)]}, indent=2))
