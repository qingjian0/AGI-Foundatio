"""Learn addresses from fresh maps. Evaluate every key, including untouched ones."""
import json

import torch
from native_gated_fcp import recurrent
from torch import nn

torch.set_num_threads(1)


def batch(n, size, gen):
    def perm(width):
        return torch.rand(size, width, generator=gen).argsort(1)
    keys = perm(32)[:, :n]
    values = perm(32)[:, :n]
    idx = perm(n)[:, :n//2]
    changed = torch.zeros_like(keys, dtype=torch.bool).scatter_(1, idx, True)
    update = values.gather(1, idx).roll(1, 1)
    target = values.scatter(1, idx, update)
    assert torch.equal(target != values, changed)
    return keys, values, idx, update, changed, target


class Memory(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.address = nn.Embedding(32, dim)
        self.gates = nn.Embedding(32, 2)
        nn.init.zeros_(self.gates.weight)

    def forward(self, data, scale=1., decay=True, orth=False):
        keys, values, idx, update, _, _ = data
        ids = torch.cat([keys, keys.gather(1, idx)], 1)
        vals = torch.cat([values, update], 1)
        k = nn.functional.normalize(self.address(ids), dim=-1)
        if orth:
            k = nn.functional.one_hot(ids, 32).float()
        v = nn.functional.one_hot(vals, 32).float()
        b, a = self.gates(ids).unbind(-1)
        b = b.sigmoid()
        b = b * scale
        a = .95 + .05*a.sigmoid() if decay else torch.ones_like(a)
        _, state = recurrent(k, k, v, b, a, k.new_zeros(len(keys), k.size(-1), 32))
        return 12 * (k[:, :keys.size(1)] @ state)



@torch.no_grad()
def test(model, seed, dim):
    for n in (8, 16, 32):
        data = batch(n, 512, torch.Generator().manual_seed(9000+n))
        _, old, _, _, changed, target = data
        for name, kw in [
            ("base", {}), ("no_decay", {"decay": False}),
            ("weak", {"scale": .75}), ("half", {"scale": .5}),
            ("orth32", {"orth": True}),
        ]:
            pred = model(data, **kw).argmax(-1)
            correct = pred == target
            print(json.dumps({"seed": seed, "dim": dim, "n": n, "arm": name,
                "total": int(changed.sum()), "updated": int((correct & changed).sum()),
                "retained": int((correct & ~changed).sum()),
                "stale": int(((pred == old) & changed).sum()),
                "perfect": int(correct.all(1).sum())}), flush=True)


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
