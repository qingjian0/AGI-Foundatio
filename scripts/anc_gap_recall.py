"""Full-sequence associative recall with equal-length randomized gap maps."""
import argparse
import json

import torch
from torch.nn import functional as F

from agi_ai.anc_scalable import ScalableANC
from scripts.anc_retention_recall import lag_key_projection


def adaptive(_module, _inputs, projected):
    # Score the previous eight projected keys by energy. No token-type labels.
    k = projected[..., :8]
    t = k.size(1)
    history = F.pad(k, (0, 0, 8, 0)).unfold(1, 8, 1)[:, :t]
    scores = history.square().mean(2).clamp_min(1e-8).log()
    weights = (2 * scores).softmax(-1)
    delayed = (history * weights.unsqueeze(2)).sum(-1)
    return torch.cat((delayed, projected[..., 8:]), -1)


def sample(g, n, facts, delay, gap=None, paired=False):
    keys = torch.rand(n, 32, generator=g).argsort(1)[:, :facts]
    if paired:
        values = torch.rand(n, 32, generator=g).argsort(1)[:, :facts] + 32
    else:
        values = torch.randint(32, 64, (n, facts), generator=g)
    if gap is None:
        # Shuffle a balanced multiset of gaps independently for every map.
        gaps = torch.rand(n, facts, generator=g).argsort(1) % 4
        extra = sum(i % 4 for i in range(facts))
    else:
        gaps = torch.full_like(keys, gap)
        extra = gap * facts
    ends = (gaps + 2).cumsum(1) - 1
    prefix = torch.randint(64, 96, (n, 2*facts + extra + delay), generator=g)
    prefix.scatter_(1, ends - gaps - 1, keys)
    prefix.scatter_(1, ends, values)
    idx = torch.rand(n, facts, generator=g).argsort(1)[:, :2 if paired else 1]
    return torch.cat((prefix.repeat_interleave(idx.size(1), 0),
                      keys.gather(1, idx).reshape(-1, 1)), 1), values.gather(1, idx).flatten()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--arm", required=True, choices=["control", "lag1", "adaptive"])
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    model = ScalableANC(64, 2, 8, 8, vocab=96).use_memory_backend("chunked")
    model.initialize_memory_retention(32, 32)
    if a.arm != "control":
        for block in model.blocks:
            hook = adaptive if a.arm == "adaptive" else lag_key_projection(8, 1)
            block.memory.project.register_forward_hook(hook)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(a.seed + 1000000)
    positions = 0
    for i in torch.randperm(3000, generator=g).tolist():
        x, y = sample(g, 16, (2, 4, 8)[i // 1000], (0, 8, 32, 128)[i % 4])
        positions += x.numel()
        opt.zero_grad(set_to_none=True)
        logits, _ = model(x)
        F.cross_entropy(logits[:, -1], y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    model.eval()
    scores = {}
    with torch.no_grad():
        for panel, gap in enumerate((None, 0, 4, 7)):
            for facts in (4, 8, 16):
                for delay in (0, 256):
                    g.manual_seed(50000000 + a.seed*100000 + panel*10000 + facts*500 + delay)
                    hits = both = 0
                    for _ in range(4):
                        x, y = sample(g, 32, facts, delay, gap, paired=True)
                        logits, _ = model(x)
                        ok = (logits[:, -1].argmax(-1) == y).reshape(-1, 2)
                        hits += int(ok.sum())
                        both += int(ok.all(1).sum())
                    scores[f"{gap}/{facts}/{delay}"] = [hits, both]
    print(json.dumps(dict(seed=a.seed, arm=a.arm, positions=positions,
                          parameters=sum(p.numel() for p in model.parameters()), scores=scores)))


if __name__ == "__main__":
    main()
