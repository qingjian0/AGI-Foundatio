"""Stress frozen addresses with hot-key churn and untouched cold keys."""
import json

import torch
from jot_address_ablation import Memory, batch
from torch import nn


@torch.no_grad()
def test(model, seed, dim):
    gen = torch.Generator().manual_seed(71931)
    size = 256
    keys = torch.rand(size, 32, generator=gen).argsort(1)
    initial = torch.randint(32, keys.shape, generator=gen)
    order = [torch.rand(size, 16, generator=gen).argsort(1) for _ in range(16)]
    offsets = torch.randint(1, 32, (16, size, 16), generator=gen)
    address = nn.functional.normalize(model.address.weight.double(), dim=-1)
    beta, alpha = model.gates.weight.double().sigmoid().unbind(-1)
    arms = ["base", "half", "no_decay"]
    if dim == 32:
        dual = torch.linalg.solve(address, torch.eye(32, dtype=torch.double)).T
        torch.testing.assert_close(address @ dual.T, torch.eye(32, dtype=torch.double))
        arms.extend(["dual", "dual_unit"])
    for arm in arms:
        state = address.new_zeros(size, dim, 32)
        target = initial.clone()
        direction = dual if arm.startswith("dual") else address

        def write(ids, vals):
            for key, val in zip(ids.T, vals.T):
                k = address[key, None]
                if arm in ("base", "half", "dual"):  # noqa: B023
                    state.mul_((.95 + .05*alpha[key])[:, None, None])  # noqa: B023
                rate = beta[key] * (.5 if arm == "half" else 1.)  # noqa: B023
                if arm == "dual_unit":  # noqa: B023
                    rate = torch.ones_like(rate)
                err = nn.functional.one_hot(val, 32) - (k @ state).squeeze(1)  # noqa: B023
                state.add_(direction[key, :, None] * (rate[:, None]*err)[:, None])  # noqa: B023

        write(keys, initial)
        for i, idx in enumerate(order, 1):
            old = target[:, :16].clone()
            target[:, :16] = (old + offsets[i-1]) % 32
            write(keys.gather(1, idx), target.gather(1, idx))
            if i in (1, 4, 16):
                pred = (address[keys] @ state).argmax(-1)
                ok = pred == target
                if arm == "dual_unit":
                    assert ok.all()
                print(json.dumps({"seed": seed, "dim": dim, "arm": arm, "rounds": i,
                    "hot": int(ok[:, :16].sum()), "cold": int(ok[:, 16:].sum()),
                    "stale": int((pred[:, :16] == old).sum()), "perfect": int(ok.all(1).sum()),
                    "norm": float(direction.norm(dim=1).max())}), flush=True)


if __name__ == "__main__":
    for dim in (16, 32):
        for seed in (17, 29, 43):
            torch.manual_seed(seed)
            model = Memory(dim)
            opt = torch.optim.AdamW(model.parameters(), lr=.04)
            gen = torch.Generator().manual_seed(seed+100)
            for _ in range(300):
                data = batch(8, 64, gen)
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(data).flatten(0,1), data[-1].flatten())
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
            test(model, seed, dim)
