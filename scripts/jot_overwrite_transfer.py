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
    def __init__(self):
        super().__init__()
        self.address = nn.Embedding(32, 16)
        self.gates = nn.Embedding(32, 2)
        nn.init.zeros_(self.gates.weight)

    def forward(self, data, erase=False):
        keys, values, idx, update, _, _ = data
        ids = torch.cat([keys, keys.gather(1, idx)], 1)
        vals = torch.cat([values, update], 1)
        k = nn.functional.normalize(self.address(ids), dim=-1)
        v = nn.functional.one_hot(vals, 32).float()
        b, a = self.gates(ids).unbind(-1)
        b = b.sigmoid()
        if erase:
            b = b.clone()
            b[:, keys.size(1):] = 0
        _, state = recurrent(k, k, v, b, .95 + .05*a.sigmoid(),
                             k.new_zeros(len(keys), 16, 32))
        return 12 * (k[:, :keys.size(1)] @ state)


@torch.no_grad()
def evaluate(model, seed, n, step):
    data = batch(n, 512, torch.Generator().manual_seed(9000+n))
    _, old, _, _, changed, target = data
    pred = model(data).argmax(-1)
    erased = model(data, True).argmax(-1)
    def hits(x, y, mask):
        return int(((x == y) & mask).sum())
    print(json.dumps({"seed": seed, "n": n, "step": step, "count": int(changed.sum()),
                          "updated": hits(pred,target,changed), "retained": hits(pred,target,~changed),
                          "stale": hits(pred,old,changed), "erased": hits(erased,target,changed),
                          "shifted": hits(pred.roll(1,1),target,changed),
                          "perfect": int((pred == target).all(1).sum())}), flush=True)


for seed in (17, 29, 43):
    torch.manual_seed(seed)
    model = Memory()
    opt = torch.optim.AdamW(model.parameters(), lr=.04)
    gen = torch.Generator().manual_seed(seed+100)
    for n in (8,16,32):
        evaluate(model,seed,n,0)
    for _ in range(300):
        data = batch(8, 64, gen)
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(data).flatten(0,1), data[-1].flatten())
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    for n in (8,16,32):
        evaluate(model,seed,n,300)
