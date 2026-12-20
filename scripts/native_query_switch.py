"""Paired query-switch diagnostic for a small native byte model."""
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.linear_attention_family import LinearAttentionFamilyModel

# Each key and value has 16 possible partners in each disjoint split.
OFFSETS = torch.randperm(32, generator=torch.Generator().manual_seed(1907))


def edges(prefix):
    return set(map(tuple, prefix.reshape(-1, 2).tolist()))


def batch(rng, size, facts, held_out=False):
    # Random permutations, disjoint byte alphabets and unique answers per map.
    def sample():
        return torch.rand(size, 32, generator=rng).argsort(1)[:, :facts]

    assert 1 <= facts <= 16
    keys = sample() + 32
    offsets = OFFSETS[16:] if held_out else OFFSETS[:16]
    used = torch.zeros(size, 32, dtype=torch.bool)
    columns = []
    for key in keys.T:
        choices = (key[:, None] + offsets) % 32
        scores = torch.rand(size, 16, generator=rng)
        scores.masked_fill_(used.gather(1, choices), -1)
        chosen = choices.gather(1, scores.argmax(1, keepdim=True))
        assert not used.gather(1, chosen).any()
        used.scatter_(1, chosen, True)
        columns.append(chosen + 128)
    values = torch.cat(columns, 1)
    prefix = torch.stack((keys, values), dim=2).flatten(1)
    queries = keys[:, [0, -1]].reshape(-1, 1)
    inputs = torch.cat((prefix.repeat_interleave(2, 0), queries), dim=1)
    return inputs, values[:, [0, -1]]


@torch.no_grad()
def score(model, examples):
    model.eval()
    x, y = examples
    pred = torch.cat([model(part)[:, -1].argmax(-1) for part in x.split(32)]).view_as(y)
    hits = pred.eq(y)
    return {"first": int(hits[:, 0].sum()), "last": int(hits[:, 1].sum()),
                "both": int(hits.all(1).sum()), "unchanged": int(pred[:, 0].eq(pred[:, 1]).sum())}


@torch.no_grad()
def all_positions(model, examples, mode="off"):
    model.eval()
    prefix = examples[0][::2, :-1]
    keys, targets = prefix[:, ::2], prefix[:, 1::2]
    x = torch.cat((prefix.repeat_interleave(keys.size(1), 0), keys.reshape(-1, 1)), 1)
    pred = torch.cat([read(model, part, mode).argmax(-1) for part in x.split(32)]).view_as(keys)
    hits = pred.eq(targets)
    return {"correct": hits.sum(0).tolist(), "all_correct": int(hits.all(1).sum()),
                "constant": int(pred.eq(pred[:, :1]).all(1).sum())}


def read(model, x, mode):
    logits = model(x)[:, -1]
    if mode == "off":
        return logits
    # The synthetic grammar supplies alternating key/value boundaries.
    # Zero initialization forces identical attention weights before learning.
    emb = model.embedding
    keys = emb(x[:, :-1:2])
    values = emb(x[:, 1:-1:2])
    if mode == "rotated":
        values = values.roll(1, dims=1)
    query = emb(x[:, -1]) @ model.address
    scores = (keys * query[:, None]).sum(-1) / 32**0.5
    if mode == "last_write":
        # Explicit inference rule, independent of the query and learned scores.
        ids = x[:, :-1:2]
        stale = (ids[:, :, None] == ids[:, None, :]).triu(1).any(-1)
        scores = scores.masked_fill(stale, -torch.inf)
    weights = scores.softmax(-1)
    retrieved = (weights.unsqueeze(-1) * values).sum(1)
    return logits + (retrieved @ emb.weight.T) * 4.0


@torch.no_grad()
def overwrite(model, examples, trained):
    """Insert a second write mid-prefix, leaving trailing distractors."""
    model.eval()
    prefix = examples[0][::2, :-1]
    keys, vals = prefix[:, ::2], prefix[:, 1::2]
    n = keys.size(1)
    alternatives = (keys[:, :1] + OFFSETS[16:]) % 32 + 128
    valid = ~(alternatives[:, :, None] == vals[:, None, :]).any(-1)
    # At 16 facts all 16 options might be occupied. Fail instead of leaking.
    assert valid.any(1).all()
    rng = torch.Generator().manual_seed(700 + n)
    index = torch.rand(valid.shape, generator=rng).masked_fill(~valid, -1).argmax(1)
    new = alternatives.gather(1, index[:, None])
    cut = 2 * (n // 2)
    a = torch.cat((prefix[:, :cut], keys[:, :1], new, prefix[:, cut:]), 1)
    b = a.clone()
    b[:, 1], b[:, cut + 1] = a[:, cut + 1], a[:, 1]
    assert not (edges(a) | edges(b)) & trained
    assert (a[:, 1] != b[:, 1]).all()

    def predict(context, query, mode):
        x = torch.cat((context, query), 1)
        return torch.cat([read(model, part, mode).argmax(-1) for part in x.split(32)])

    result = {}
    # Probe an unchanged key that precedes the second write.
    control = predict(prefix, keys[:, 1:2], "aligned")
    for mode in ("aligned", "last_write"):
        left, right = [predict(c, keys[:, :1], mode) for c in (a, b)]
        other = torch.stack([predict(c, keys[:, 1:2], mode) for c in (a, b)])
        ok = (left == new[:, 0]) & (right == vals[:, 0])
        result[mode] = {"both": int(ok.sum()), "same": int((left == right).sum()),
                            "latest": int((left == new[:, 0]).sum() + (right == vals[:, 0]).sum()),
                            "unaffected_hits": int((other == vals[:, 1]).sum()),
                            "lost": int(((control == vals[:, 1]) & (other != vals[:, 1])).sum()),
                            "control_hits": int((control == vals[:, 1]).sum())}
    return result


def run(seed, randomized, binding=False):
    selector = torch.Generator().manual_seed(80000 + seed)
    maps = hashlib.sha256()
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1000)
    held = torch.Generator().manual_seed(90001)
    probes = {n: batch(held, 256, n, held_out=True) for n in (2, 4, 8, 16)}
    familiar = {n: batch(held, 256, n) for n in probes}
    trained = set()
    model = LinearAttentionFamilyModel({
        "family": "linear_attention", "parameter_target": 23104,
        "parameter_tolerance_pct": 0,
        "factors": {"kernel_map": "elu_plus_one", "feature_dim": 16,
                    "recurrent_update": "additive_accumulator", "position": "none",
                    "depth": 2, "context": 64},
    }, activation_checkpoint_chunk_size=None)
    assert model.count_parameters() == 23104
    if binding:
        model.address = torch.nn.Parameter(torch.zeros(32, 32))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    before = {n: score(model, p) for n, p in probes.items()}
    initial = all_positions(model, probes[4], "aligned") if binding else None
    model.train()
    seen = set()
    for _ in range(600):
        x, y = batch(rng, 16, 4)
        prefix = x[::2, :-1]
        trained.update(edges(prefix))
        maps.update(bytes(prefix.flatten().tolist()))
        if randomized:
            positions = torch.rand(16, 4, generator=selector).argsort(1)[:, :2]
            x[:, -1] = prefix[:, ::2].gather(1, positions).flatten()
            y = prefix[:, 1::2].gather(1, positions)
        seen.update(tuple(row) for row in x[::2, :-1].tolist())
        loss = F.cross_entropy(read(model, x, "aligned" if binding else "off"), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    assert not seen.intersection(map(tuple, probes[4][0][::2, :-1].tolist()))
    novel = set().union(*(edges(p[0][::2, :-1]) for p in probes.values()))
    known = set().union(*(edges(p[0][::2, :-1]) for p in familiar.values()))
    assert known == trained and len(trained) == len(novel) == 512
    assert trained.isdisjoint(novel)
    for column in (0, 1):
        assert len({pair[column] for pair in trained}) == 32
        assert len({pair[column] for pair in novel}) == 32
    assert not seen.intersection(map(tuple, familiar[4][0][::2, :-1].tolist()))
    matched = {n: all_positions(model, p, "aligned" if binding else "off")
               for n, p in familiar.items()}
    after = {n: score(model, p) for n, p in probes.items()}
    digest = hashlib.sha256(bytes(probes[4][0].flatten().tolist())).hexdigest()
    modes = ("off", "aligned", "rotated") if binding else ("off",)
    tests = {mode: {n: all_positions(model, p, mode) for n, p in probes.items()}
             for mode in modes}
    updates = {n: overwrite(model, probes[n], trained) for n in (4, 8, 16)} if binding else {}
    return {"seed": seed, "updates": updates, "familiar": matched, "pair_counts": [len(trained), len(novel), len(trained & novel)], "binding": binding, "initial": initial, "tests": tests,
                "parameters": sum(p.numel() for p in model.parameters()),
                "randomized": randomized, "maps": maps.hexdigest(),
                "full": all_positions(model, probes[4]), "four_fact_input_sha256": digest, "before": before, "backbone_after": after}


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = []
    for seed in (17, 29, 43):
        pair = [run(seed, True, flag) for flag in (False, True)]
        for field in ("maps", "before", "four_fact_input_sha256"):
            assert pair[0][field] == pair[1][field]
        for row in pair:
            print("OVERWRITE", json.dumps([seed, row["updates"]]), flush=True)
            results.append(row)
    Path("query-switch.json").write_text(json.dumps(results, indent=2) + "\n")
