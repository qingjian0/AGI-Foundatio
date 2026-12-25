"""Paired fixed/adaptive ridge CPU real-text pilot; no model publication."""
import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from agi_ai.anc_adaptive_ridge_model import AdaptiveRidgeANC

TRAIN_SHA = "63064d9dbec912a6d0e89089b16544e5488fbdc06293be4fa8df3c64d37739f0"
EVAL_SHA = "e5da06f2db7559a6539f9a8f48f3ceaa4395f82800160f48f8c4208f4be57c27"


def pinned(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("source digest mismatch")
    return torch.tensor(list(raw), dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--heldout", required=True)
    parser.add_argument("--seed", type=int, choices=(17, 29, 53), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, dev = pinned(args.train, TRAIN_SHA), pinned(args.heldout, EVAL_SHA)
    generator = torch.Generator().manual_seed(args.seed)
    steps, length = 500, 32
    starts = torch.randint(len(train) - length, (steps, 2), generator=generator)
    positions = {
        int(i) + j for i in starts.flatten() for j in range(1, length + 1)
    }
    torch.manual_seed(args.seed)
    initial = AdaptiveRidgeANC(width=32, layers=2, group_dim=8, memory_dim=8)
    results = []

    for fixed in (True, False):
        model = copy.deepcopy(initial)
        for block in model.blocks:
            block.memory.fixed_decay = fixed
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

        def loss(batch, model=model):
            logits = model(batch[:, :-1])[0]
            return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())

        started = time.perf_counter()
        for offsets in starts:
            batch = torch.stack([train[i:i + length + 1] for i in offsets])
            optimizer.zero_grad()
            objective = loss(batch)
            if not torch.isfinite(objective):
                raise FloatingPointError("nonfinite training loss")
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        elapsed = time.perf_counter() - started

        observed = [[] for _ in model.blocks]

        def record(layer_id):
            def hook(module, inputs, observed=observed):
                x = inputs[0]
                if module.fixed_decay:
                    gate = torch.full(x.shape[:2], module.decay, dtype=torch.float64)
                else:
                    d = module.project(x)[..., 2 * module.k:3 * module.k].double().mean(-1)
                    gate = module.min_decay + (
                        module.max_decay - module.min_decay
                    ) * d.sigmoid()
                observed[layer_id].append(gate.flatten())
            return hook

        handles = [
            block.memory.register_forward_pre_hook(record(i))
            for i, block in enumerate(model.blocks)
        ]
        model.eval()
        with torch.no_grad():
            batches = dev.unfold(0, length + 1, length)
            bpb = sum(loss(batch[None]).item() for batch in batches) / len(batches) / math.log(2)
        for handle in handles:
            handle.remove()

        gate_ranges = []
        for layer_id, values in enumerate(observed):
            gate = torch.cat(values)
            gate_ranges.append({
                "layer": layer_id,
                "minimum": gate.min().item(),
                "maximum": gate.max().item(),
                "mean": gate.mean().item(),
            })
        row = {
            "model": "fixed" if fixed else "adaptive",
            "seed": args.seed,
            "parameters": sum(p.numel() for p in model.parameters()),
            "heldout_bpb": bpb,
            "seconds": elapsed,
            "training_bytes": steps * 2 * length,
            "distinct_target_positions": len(positions),
            "eval_bytes": len(batches) * length,
            "heldout_decay": gate_ranges,
            "train_hash": TRAIN_SHA,
            "eval_hash": EVAL_SHA,
        }
        results.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)

    assert results[0]["parameters"] == results[1]["parameters"]
    print(json.dumps({
        "seed": args.seed,
        "adaptive_minus_fixed_bpb": results[1]["heldout_bpb"] - results[0]["heldout_bpb"],
    }, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
