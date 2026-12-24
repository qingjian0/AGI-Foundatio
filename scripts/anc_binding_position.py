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
    rng = torch.Generator().manual_seed(723810)
    k, v = maps(rng, 2048)
    scores = {}
    for n, delay in [(4, 0), (4, 256), (8, 0), (16, 0), (20, 0)]:
        # Same nested records for all arms. Query every position.
        base = torch.stack((k, v), -1).reshape(256, 32, 2)
        prefix = base[:, :n].flatten(1)
        noise = torch.randint(64, 96, (len(base), delay), generator=rng)
        context = torch.cat((prefix, noise), 1).repeat_interleave(n, 0)
        x = torch.cat((context, base[:, :n, 0].reshape(-1, 1)), 1)
        pred = torch.cat([model(b)[0][:, -1].argmax(-1) for b in x.split(64)])
        ok = pred.reshape(-1, n) == base[:, :n, 1]
        scores[f"{n}/{delay}"] = dict(by_position=ok.sum(0).tolist(),
                                      complete=int(ok.all(1).sum()))
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arm", choices=("records", "rotate", "shuffle"), required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    model = ScalableANC(64, 2, 8, 8, vocab=256).use_memory_backend("chunked")
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(100000 + a.seed)
    filler = torch.Generator().manual_seed(200000 + a.seed)
    perm = torch.Generator().manual_seed(400000 + a.seed)
    positions = 0
    for i in range(2000):
        x, y = examples(*maps(g, 8))
        if i % 4 == 3:
            d = (8, 32)[(i // 4) % 2]
            noise = torch.randint(64, 96, (8, d), generator=filler).repeat_interleave(4, 0)
            if (i // 8) % 2:
                pairs = torch.cat((x[::4, :-1], competing(x, d)), 1).reshape(8, -1, 2)
                n = pairs.size(1)
                if a.arm == "rotate":
                    shifts = (torch.arange(8) + 8 * (i // 16)) % (n // 4)
                    order = (torch.arange(n)[None] - 4 * shifts[:, None]) % n
                    pairs = pairs[torch.arange(8)[:, None], order]
                elif a.arm == "shuffle":
                    order = torch.rand(8, n, generator=perm).argsort(1)
                    pairs = pairs[torch.arange(8)[:, None], order]
                x = torch.cat((pairs.flatten(1).repeat_interleave(4, 0), x[:, -1:]), 1)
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
    print(json.dumps(dict(seed=a.seed, arm=a.arm, positions=positions, scores=evaluate(model))))


if __name__ == "__main__":
    main()
