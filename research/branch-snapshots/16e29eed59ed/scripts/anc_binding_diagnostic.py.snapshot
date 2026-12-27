"""Byte binding diagnostic: fixed versus resampled maps, all four queries."""
import argparse
import json

import torch
from torch.nn import functional as F

from agi_ai.anc_scalable import ScalableANC


def maps(g, n):
    # Every group of eight maps covers all keys and all values.
    def draw():
        return torch.rand(n // 8, 32, generator=g).argsort(1).reshape(n, 4)
    return draw(), draw() + 32


def examples(k, v):
    prefix = torch.stack((k, v), -1).flatten(1).repeat_interleave(4, 0)
    return torch.cat((prefix, k.reshape(-1, 1)), 1), v.flatten()


@torch.no_grad()
def score(model, k, v):
    x, y = examples(k, v)
    pred = torch.cat([model(b)[0][:, -1].argmax(-1) for b in x.split(128)])
    ok = (pred == y).view(-1, 4)
    return dict(hits=int(ok.sum()), complete=int(ok.all(1).sum()),
                wrong_query=int((pred == v.roll(1, 1).flatten()).sum()),
                in_map=int((pred.view(-1, 4, 1) == v[:, None]).any(-1).sum()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    k, v = maps(torch.Generator().manual_seed(90201), 32)
    unseen = maps(torch.Generator().manual_seed(90202), 512)
    for arm in ("fixed", "fresh"):
        torch.manual_seed(a.seed)
        model = ScalableANC(64, 2, 8, 8, vocab=256).use_memory_backend("chunked")
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        g = torch.Generator().manual_seed(100000 + a.seed)
        curve = {}
        for i in range(2000):
            if arm == "fixed":
                if i % 4 == 0:
                    order = torch.randperm(32, generator=g).view(4, 8)
                ids = order[i % 4]
                x, y = examples(k[ids], v[ids])
            else:
                x, y = examples(*maps(g, 8))
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x)[0][:, -1], y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if i + 1 in (250, 1000, 2000):
                model.eval()
                curve[i+1] = dict(reference=score(model, k, v),
                                  reordered=score(model, k.flip(1), v.flip(1)),
                                  rebound=score(model, k, v.roll(1, 1)),
                                  unseen=score(model, *unseen))
                model.train()
        print(json.dumps(dict(seed=a.seed, arm=arm, curve=curve)), flush=True)


if __name__ == "__main__":
    main()
