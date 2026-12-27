"""Full-sequence associative recall with equal-length randomized gap maps."""
import argparse
import json
from functools import partial

import torch
from torch.nn import functional as F

from agi_ai.anc_scalable import ScalableANC
from scripts.anc_retention_recall import lag_key_projection


def adaptive(_module, _inputs, projected, *, recent=False, slope=0.5):
    # Score the previous eight projected keys by energy. No token-type labels.
    k = projected[..., :8]
    t = k.size(1)
    history = F.pad(k, (0, 0, 8, 0)).unfold(1, 8, 1)[:, :t]
    scores = history.square().mean(2).clamp_min(1e-8).log()
    logits = 2 * scores
    if recent:
        logits = logits + slope * projected.new_tensor(range(8))
    weights = logits.softmax(-1)
    delayed = (history * weights.unsqueeze(2)).sum(-1)
    return torch.cat((delayed, projected[..., 8:]), -1)


def sample(g, n, facts, delay, gap=None, paired=False, wide=False):
    keys = torch.rand(n, 32, generator=g).argsort(1)[:, :facts]
    if paired:
        values = torch.rand(n, 32, generator=g).argsort(1)[:, :facts] + 32
    else:
        values = torch.randint(32, 64, (n, facts), generator=g)
    if wide:
        # Complementary pairs keep every row the same length. Across
        # 16 maps each gap occurs equally often, even for two facts.
        assert gap is None and facts % 2 == 0 and n % 4 == 0
        low = torch.arange(n * facts // 2) % 4
        low = low[torch.randperm(low.numel(), generator=g)].view(n, -1)
        pool = torch.cat((low, 7 - low), dim=1)
        gaps = pool.gather(1, torch.rand(n, facts, generator=g).argsort(1))
        extra = 7 * facts // 2
    elif gap is None:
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


def gated_hook(module, inputs, projected, *, bias_only=False):
    # Per-token slope from the current causal key. Zero init matches recent.
    theta = module.recency_theta
    z = theta[8]
    if not bias_only:
        z = z + F.linear(projected[..., :8], theta[:8].view(1, 8))
    return adaptive(module, inputs, projected, recent=True, slope=z.sigmoid())


def recent_hook(module, inputs, projected):
    return adaptive(module, inputs, projected, recent=True)


@torch.no_grad()
def interference(model, seed):
    # True key fixed at lag 4 or 5. Mirror decoys around it by
    # swapping the same two unused keys with fillers. No positional cue
    # marks the true key, so this probes binding under distribution shift.
    scores = {}
    for gap in (3, 4):
        for near, offsets in {"outside": (), "older": (-2, -1),
                              "split": (-2, 1), "split2": (-1, 2),
                              "newer": (2, 1)}.items():
            g = torch.Generator().manual_seed(9000000 + seed)
            hits = both = 0
            for _ in range(12):
                keys = torch.rand(32, 32, generator=g).argsort(1)[:, :24].reshape(32, 8, 3)
                vals = torch.rand(32, 32, generator=g).argsort(1)[:, :8] + 32
                records = torch.randint(64, 96, (32, 8, 12), generator=g)
                records[:, :, -1] = vals
                records[:, :, -2-gap] = keys[:, :, 0]
                records[:, :, 1:3] = keys[:, :, 1:]
                for j, delta in enumerate(offsets):
                    pos = 10 - gap + delta
                    assert 3 <= pos <= 10 and pos != 10 - gap
                    records[:, :, [1+j, pos]] = records[:, :, [pos, 1+j]]
                idx = torch.rand(32, 8, generator=g).argsort(1)[:, :2]
                query = keys[:, :, 0].gather(1, idx).reshape(-1, 1)
                target = vals.gather(1, idx)
                prefix = records.flatten(1).repeat_interleave(2, dim=0)
                logits, _ = model(torch.cat((prefix, query), dim=1))
                ok = logits[:, -1].argmax(-1).view(-1, 2) == target
                hits += int(ok.sum())
                both += int(ok.all(1).sum())
            scores[f"{gap}/{near}"] = [hits, both]
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--arm", required=True, choices=["control", "lag1", "adaptive", "recent", "gated"])
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--wide", action="store_true")
    a = p.parse_args()
    if a.sweep and a.arm not in ("recent", "adaptive"):
        p.error("--sweep requires recent or adaptive")
    handles = []
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    model = ScalableANC(64, 2, 8, 8, vocab=96).use_memory_backend("chunked")
    model.initialize_memory_retention(32, 32)
    if a.arm != "control":
        for block in model.blocks:
            if a.arm == "gated":
                block.memory.project.register_parameter(
                    "recency_theta", torch.nn.Parameter(torch.zeros(9)))
            hook = {"gated": gated_hook, "adaptive": adaptive, "recent": recent_hook, "lag1": lag_key_projection(8, 1)}[a.arm]
            handles.append(block.memory.project.register_forward_hook(hook))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(a.seed + 1000000)
    positions = 0
    for i in torch.randperm(3000, generator=g).tolist():
        x, y = sample(g, 16, (2, 4, 8)[i // 1000], (0, 8, 32, 128)[i % 4], wide=a.wide)
        positions += x.numel()
        opt.zero_grad(set_to_none=True)
        logits, _ = model(x)
        F.cross_entropy(logits[:, -1], y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    model.eval()
    if a.arm == "gated":
        result = evaluate(model, a, positions)
        result["theta"] = [b.memory.project.recency_theta.detach().tolist() for b in model.blocks]
        for handle in handles:
            handle.remove()
        for block in model.blocks:
            block.memory.project.register_forward_hook(partial(gated_hook, bias_only=True))
        result["bias_only"] = evaluate(model, a, positions)
        print(json.dumps(result))
        return
    if not a.sweep:
        print(json.dumps(evaluate(model, a, positions)))
        return
    results = {}
    for slope in (0.0, 0.125, 0.25, 0.5):
        for handle in handles:
            handle.remove()
        hook = partial(adaptive, recent=True, slope=slope)
        handles = [block.memory.project.register_forward_hook(hook) for block in model.blocks]
        results[str(slope)] = evaluate(model, a, positions)
    print(json.dumps(results))


@torch.no_grad()
def evaluate(model, a, positions):
    g = torch.Generator()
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
    return dict(seed=a.seed, wide=a.wide, arm=a.arm, positions=positions, interference=interference(model, a.seed),
                          parameters=sum(p.numel() for p in model.parameters()), scores=scores)


if __name__ == "__main__":
    main()
