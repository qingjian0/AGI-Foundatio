"""Matched delay and competing records on byte recall."""
import argparse
import json

import torch
from torch.nn import functional as F

from agi_ai.anc_scalable import ScalableANC


from scripts.anc_binding_diagnostic import maps, examples


@torch.no_grad()
def evaluate(model):
    k, v = maps(torch.Generator().manual_seed(90202), 512)
    x, y = examples(k, v)
    noise = torch.randint(64, 96, (512, 256), generator=torch.Generator().manual_seed(90203))
    pairs = x[::4, :-1].reshape(64, 8, 8)
    scores = {}
    for size in (4, 8, 16):
        # Neighbouring maps in each group have disjoint keys and values.
        extra = [pairs.roll(j, 1).reshape(512, 8) for j in range(1, size // 4)]
        prefix = torch.cat(extra + [x[::4, :-1]], 1)
        assert prefix.size(1) == size * 2
        for d in (0, 8, 32, 128, 256):
            context = torch.cat((prefix, noise[:, :d]), 1).repeat_interleave(4, 0)
            inputs = torch.cat((context, x[:, -1:]), 1)
            pred = torch.cat([model(b)[0][:, -1].argmax(-1) for b in inputs.split(64)])
            ok = (pred == y).view(-1, 4)
            scores[f"{size}/{d}"] = [int(ok.sum()), int(ok.all(1).sum()),
                                     int((pred == v.roll(1, 1).flatten()).sum())]
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arm", choices=("plain", "mixed"), required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    model = ScalableANC(64, 2, 8, 8, vocab=256).use_memory_backend("chunked")
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(100000 + a.seed)
    filler = torch.Generator().manual_seed(200000 + a.seed)
    positions = 0
    for i in range(2000):
        x, y = examples(*maps(g, 8))
        if a.arm == "mixed" and i % 4 == 3:
            d = (8, 32)[(i // 4) % 2]
            noise = torch.randint(64, 96, (8, d), generator=filler).repeat_interleave(4, 0)
            x = torch.cat((x[:, :-1], noise, x[:, -1:]), 1)
        positions += x.numel()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x)[0][:, -1], y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    model.eval()
    print(json.dumps(dict(seed=a.seed, arm=a.arm, positions=positions, scores=evaluate(model))))


if __name__ == "__main__":
    main()
