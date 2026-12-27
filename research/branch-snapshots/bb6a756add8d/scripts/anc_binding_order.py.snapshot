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
    k, v = maps(torch.Generator().manual_seed(990721), 256)
    x, y = examples(k, v)
    noise = torch.randint(64, 96, (256, 256), generator=torch.Generator().manual_seed(990722))
    records = x[::4, :-1]
    panels = {"clean": records, "noise256": torch.cat((records, noise), 1)}
    for d in (8, 24, 32):
        extra = competing(x, d)
        assert all(len(set(row)) == 8+d for row in torch.cat((records, extra), 1).tolist())
        panels[f"noise{d}"] = torch.cat((records, noise[:, :d]), 1)
        panels[f"before{d}"] = torch.cat((extra, records), 1)
        panels[f"after{d}"] = torch.cat((records, extra), 1)
    scores = {}
    for name, prefix in panels.items():
        inputs = torch.cat((prefix.repeat_interleave(4, 0), x[:, -1:]), 1)
        pred = torch.cat([model(b)[0][:, -1].argmax(-1) for b in inputs.split(64)])
        ok = (pred == y).view(-1, 4)
        scores[name] = [int(ok.sum()), int(ok.all(1).sum()),
                        int((pred == v.roll(1, 1).flatten()).sum())]
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arm", choices=("prefix", "mixed", "records"), required=True)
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
        if i % 4 == 3:
            d = (8, 32)[(i // 4) % 2]
            noise = torch.randint(64, 96, (8, d), generator=filler).repeat_interleave(4, 0)
            if a.arm == "prefix":
                x = torch.cat((noise, x), 1)
            else:
                if a.arm == "records" and (i // 8) % 2:
                    noise = competing(x, d).repeat_interleave(4, 0)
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
