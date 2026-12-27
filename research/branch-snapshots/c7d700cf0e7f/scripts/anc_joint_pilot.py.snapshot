"""Paired CPU pilot: same text windows and initialization, optional recall loss."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.anc_scalable import ScalableANC
from scripts.anc_retention_recall import batch, paired_query_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--language-only", action="store_true")
    parser.add_argument("--curve-extra", type=Path)
    args = parser.parse_args()
    train, heldout = args.train.read_bytes(), args.heldout.read_bytes()
    if min(len(train), len(heldout)) < 129 or train == heldout or args.steps < 1:
        parser.error("need distinct documents >=129 bytes and positive steps")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    starts = torch.randint(len(train) - 128, (args.steps,),
                           generator=torch.Generator().manual_seed(args.seed))
    valid = torch.tensor([list(heldout[i:i+129])
                          for i in [(len(heldout)-129)*j//15 for j in range(16)]])
    config = dict(width=64, layers=2, group_dim=8, memory_dim=8, vocab=256)
    for arm, weight in (("language", 0.0), ("joint", 0.1), ("blind", 0.1)):
        if args.language_only and weight:
            continue
        torch.manual_seed(args.seed)
        model = ScalableANC(**config).use_memory_backend("chunked")
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        rng = torch.Generator().manual_seed(1000000 + args.seed)
        blind_rng = torch.Generator().manual_seed(3000000 + args.seed)
        extra = 0
        for step, start in enumerate(starts.tolist()):
            window = torch.tensor([list(train[start:start+129])])
            logits, _ = model(window[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), window[:, 1:].flatten())
            if weight:
                x, y = batch(rng, 8, 4, (0, 8, 32)[step % 3])
                if arm == "blind":
                    # Preserve map, label and compute. Resample query independently
                    # from the four keys (matches original with probability 1/4).
                    idx = torch.randint(4, (len(x), 1), generator=blind_rng)
                    x[:, -1] = x[:, :8:2].gather(1, idx).flatten()
                pred, _ = model(x)
                loss = loss + weight * F.cross_entropy(pred[:, -1], y)
                extra += x.numel()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if args.curve_extra and not weight and (step+1) % 1000 == 0:
                from scripts.anc_curve import measure
                model.eval()
                measure(model, train, starts[:step+1], heldout, args.curve_extra.read_bytes())
                model.train()
        model.eval()
        scores = {}
        with torch.no_grad():
            logits, _ = model(valid[:, :-1])
            bpb = F.cross_entropy(logits.flatten(0, 1), valid[:, 1:].flatten()).item() / math.log(2)
            paired = paired_query_scores(model, 12000000)
            for facts in (4, 8, 16):
                for delay in (0, 32, 256):
                    g = torch.Generator().manual_seed(9000000 + 1000 * facts + delay)
                    hits = 0
                    for _ in range(8):
                        x, y = batch(g, 32, facts, delay)
                        pred, _ = model(x)
                        hits += int((pred[:, -1].argmax(-1) == y).sum())
                    scores[f"{facts}:{delay}"] = hits / 256
        report = dict(arm=arm, seed=args.seed, steps=args.steps, recall_weight=weight,
                      train_sha256=hashlib.sha256(train).hexdigest(),
                      heldout_sha256=hashlib.sha256(heldout).hexdigest(),
                      text_positions=128*args.steps, extra_recall_positions=extra,
                      heldout_bpb=bpb, recall=scores, paired=paired, config=config)
        print(json.dumps(report, allow_nan=False), flush=True)
        torch.save(dict(model=model.state_dict(), report=report), args.out / f"{arm}.pt")


if __name__ == "__main__":
    main()
