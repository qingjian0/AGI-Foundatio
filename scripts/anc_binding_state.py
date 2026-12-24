"""Matched delay and competing records on byte recall."""
import argparse
import json

import torch
from torch.nn import functional as F

from agi_ai.anc_scalable import ScalableANC


from scripts.anc_binding_diagnostic import maps, examples


def competing(x, length):
    # Each group of eight maps partitions both alphabets.
    groups = x[::4, :-1].reshape(-1, 8, 8)
    return torch.cat([groups.roll(j, 1).reshape(-1, 8)
                      for j in range(1, length // 8 + 1)], 1)


@torch.no_grad()
def evaluate(model):
    model.requires_grad_(False)
    def data(seed, count, n):
        k, v = maps(torch.Generator().manual_seed(seed), count * 8)
        pairs = torch.stack((k, v), -1).reshape(count, 32, 2)
        prefix = pairs[:, :n].flatten(1)
        features = []
        for batch in prefix.split(128):
            _, state = model(batch)
            features.append(torch.cat([t.flatten(1) for layer in state for t in layer], 1))
        return torch.cat(features).double(), pairs[:, :4, 0], pairs[:, :4, 1]-32, prefix

    out = {}
    for n in (4, 20):
        h, q, y, _ = data(951112, 16384, n)
        z, keys, target, prefix = data(951113, 512, n)
        mean = h.mean(0)
        scale = h.std(0).clamp_min(1e-6)
        h = (h-mean)/scale
        z = (z-mean)/scale
        weights = []
        for key in range(32):
            rows, cols = torch.where(q == key)
            a = h[rows]
            b = F.one_hot(y[rows, cols], 32).double()
            weights.append(torch.linalg.solve(a.T @ a + 0.05*len(rows)*torch.eye(a.size(1)), a.T @ b))
        scores = (z @ torch.stack(weights).flatten(1).T).view(len(z), 32, 32)
        pred = scores[torch.arange(len(z))[:, None], keys].argmax(-1)
        x = torch.cat((prefix.repeat_interleave(4, 0), keys.reshape(-1, 1)), 1)
        logits = torch.cat([model(b)[0][:, -1] for b in x.split(64)])
        native = logits[:, 32:64].argmax(-1).view(-1, 4)
        hit = pred == target
        out[n] = dict(width=z.size(1), probe=int(hit.sum()),
                      wrong=int((pred.roll(1, 1) == target).sum()),
                      native=int((native == target).sum()),
                      rescue=int((hit & (native != target)).sum()),
                      full=int((logits.argmax(-1)-32 == target.flatten()).sum()))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arm", choices=("rotate", "early25", "early50"), required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    model = ScalableANC(64, 2, 8, 8, vocab=256).use_memory_backend("chunked")
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(100000 + a.seed)
    filler = torch.Generator().manual_seed(200000 + a.seed)
    perm = torch.Generator().manual_seed(400000 + a.seed)
    # Nested randomized overrides, stratified by original query block.
    rates = {"rotate": 0, "early25": 25, "early50": 50}
    schedules = {}
    for blocks in (2, 5):
        count = 1000 // blocks
        ranks = torch.stack([torch.randperm(count, generator=perm) for _ in range(blocks)])
        schedules[blocks] = (ranks.t().reshape(125, 8) < count * rates[a.arm] // 100)
    counts = {2: torch.zeros(2, dtype=torch.long), 5: torch.zeros(5, dtype=torch.long)}
    positions = 0
    for i in range(2000):
        x, y = examples(*maps(g, 8))
        if i % 4 == 3:
            d = (8, 32)[(i // 4) % 2]
            noise = torch.randint(64, 96, (8, d), generator=filler).repeat_interleave(4, 0)
            if (i // 8) % 2:
                pairs = torch.cat((x[::4, :-1], competing(x, d)), 1).reshape(8, -1, 2)
                n = pairs.size(1)
                blocks = n // 4
                shifts = (torch.arange(8) + 8 * (i // 16)) % blocks
                order = (torch.arange(n)[None] - 4 * shifts[:, None]) % n
                pairs = pairs[torch.arange(8)[:, None], order]
                chosen = shifts.masked_fill(schedules[blocks][i // 16], 0)
                counts[blocks] += torch.bincount(chosen, minlength=blocks)
                idx = 4 * chosen[:, None] + torch.arange(4)
                target = pairs[torch.arange(8)[:, None], idx].reshape(-1, 2)
                if a.arm == "rotate":
                    assert torch.equal(target[:, 0], x[:, -1]) and torch.equal(target[:, 1], y)
                x = torch.cat((pairs.flatten(1).repeat_interleave(4, 0), target[:, :1]), 1)
                y = target[:, 1]
            else:
                x = torch.cat((x[:, :-1], noise, x[:, -1:]), 1)
        positions += x.numel()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x)[0][:, -1], y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    assert positions == 896000
    model.eval()
    print(json.dumps(dict(seed=a.seed, arm=a.arm, positions=positions, counts={n: c.tolist() for n, c in counts.items()}, scores=evaluate(model))))


if __name__ == "__main__":
    main()
