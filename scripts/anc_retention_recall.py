"""Matched end-to-end delayed associative recall, trained from random initialization."""
import argparse
import json
import time

import torch
from torch.nn import functional as F
from agi_ai.anc_scalable import ScalableANC
from agi_ai.anc_split_retention import SplitRetentionMemory


def batch(rng, n, facts, delay):
    keys = torch.rand(n, 32, generator=rng).argsort(dim=1)[:, :facts]
    values = torch.randint(32, (n, facts), generator=rng) + 32
    idx = torch.randint(facts, (n, 1), generator=rng)
    pairs = torch.stack((keys, values), dim=-1).flatten(1)
    filler = torch.randint(64, 96, (n, delay), generator=rng)
    query = keys.gather(1, idx)
    return torch.cat((pairs, filler, query), dim=1), values.gather(1, idx).flatten()


def paired_query_scores(model, base_seed):
    """Measure correct answers for two queries to the same distinct-value map."""
    scores = {}
    for facts in (4, 8, 16):
        for delay in (0, 128, 256):
            rng = torch.Generator().manual_seed(base_seed + 1000 * facts + delay)
            hits = both = changed = 0
            for _ in range(4):
                n = 32
                keys = torch.rand(n, 32, generator=rng).argsort(dim=1)[:, :facts]
                values = torch.rand(n, 32, generator=rng).argsort(dim=1)[:, :facts] + 32
                query = torch.rand(n, facts, generator=rng).argsort(dim=1)[:, :2]
                pairs = torch.stack((keys, values), dim=-1).flatten(1)
                filler = torch.randint(64, 96, (n, delay), generator=rng)
                prefix = torch.cat((pairs, filler), dim=1)
                ids = keys.gather(1, query)
                target = values.gather(1, query)
                left = torch.cat((prefix, ids[:, :1]), dim=1)
                right = torch.cat((prefix, ids[:, 1:]), dim=1)
                logits, _ = model(torch.cat((left, right), dim=0))
                pred = logits[:, -1].argmax(-1).reshape(2, n).t()
                correct = pred == target
                hits += int(correct.sum())
                both += int(correct.all(dim=1).sum())
                changed += int((pred[:, 0] != pred[:, 1]).sum())
            scores[f"{facts}:{delay}"] = {
                "queries": 256, "maps": 128, "hits": hits,
                "both_correct": both, "prediction_changed": changed,
            }
    return scores


@torch.no_grad()
def memory_probe(model, half, donor_seed, probe):
    """Swap parameter groups or apply an initialization rule without added parameters."""
    copied = []
    with torch.random.fork_rng(devices=[]):
        if probe in ("project", "output", "address", "write", "reverse"):
            torch.manual_seed(donor_seed)
            donor = ScalableANC(64, 2, 8, 8, vocab=96).use_memory_backend("chunked")
            donor.initialize_memory_retention(*half)
        for i, block in enumerate(model.blocks):
            dst = block.memory
            k = dst.key_dim
            if probe in ("project", "reverse"):
                dst.project.load_state_dict(donor.blocks[i].memory.project.state_dict())
                copied.extend([f"blocks.{i}.memory.project.weight",
                               f"blocks.{i}.memory.project.bias"])
            if probe in ("output", "reverse"):
                dst.output.load_state_dict(donor.blocks[i].memory.output.state_dict())
                copied.append(f"blocks.{i}.memory.output.weight")
            if probe in ("address", "write"):
                # Retention is initialized identically in both models; keep it fixed.
                rows = slice(0, 2*k) if probe == "address" else slice(3*k, None)
                src = donor.blocks[i].memory.project
                dst.project.weight[rows].copy_(src.weight[rows])
                dst.project.bias[rows].copy_(src.bias[rows])
                copied.extend([f"blocks.{i}.memory.project.weight[{rows.start}:{rows.stop}]",
                               f"blocks.{i}.memory.project.bias[{rows.start}:{rows.stop}]"])
            if probe == "zero-bias":
                dst.project.bias[:2*k].zero_()
            if probe == "balanced-write":
                # Match the approximate default Linear row norm while avoiding
                # correlated value rows. Give gates input-independent initial
                # values; gradients remain enabled on every row.
                start = 3 * k
                stop = start + dst.value_dim
                torch.nn.init.orthogonal_(dst.project.weight[start:stop], gain=3**-0.5)
                dst.project.bias[start:stop].zero_()
                dst.project.weight[stop:].zero_()
                dst.project.bias[stop:].zero_()
            if probe == "aligned":
                # Equal at initialization only; both projections remain independently trainable.
                dst.project.weight[k:2*k].copy_(dst.project.weight[:k])
                dst.project.bias[k:2*k].copy_(dst.project.bias[:k])
    return copied


def lag_key_projection(key_dim, lag):
    """Full-sequence probe only. Shift before internal chunking, reset at each example."""
    def shift(_module, _inputs, projected):
        keys = projected[..., :key_dim]
        delayed = F.pad(keys, (0, 0, lag, 0))[:, :keys.size(1)]
        return torch.cat((delayed, projected[..., key_dim:]), dim=-1)
    return shift


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--curriculum", action="store_true")
    p.add_argument("--matched-mixture", action="store_true")
    p.add_argument("--swap-seed", type=int, help=(
        "Fixed matched-mixture diagnostic: keep evaluation on --seed and "
        "swap initialization or order, or shift data to a disjoint seed range."
    ))
    p.add_argument("--fresh-arm", choices=("data", "data_init"),
                   help="Only run the selected disjoint-data arm of the matched diagnostic")
    p.add_argument("--component", choices=("embed", "head", "recurrent", "memory", "projections"))
    p.add_argument("--memory-probe", choices=("control", "project", "output", "address",
                                                "write", "reverse", "zero-bias", "aligned", "balanced-write", "lag1", "lag2"))
    p.add_argument("--paired-eval-seed", type=int, default=90000000)
    args = p.parse_args()
    if args.memory_probe and (args.fresh_arm != "data" or args.component):
        p.error("--memory-probe requires --fresh-arm data without --component")
    if args.component and args.fresh_arm != "data":
        p.error("--component requires --fresh-arm data")
    if args.fresh_arm and args.swap_seed is None:
        p.error("--fresh-arm requires --swap-seed")
    if args.swap_seed is not None and (not args.matched_mixture or args.swap_seed == args.seed):
        p.error("--swap-seed requires --matched-mixture and a distinct seed")
    if args.curriculum and args.matched_mixture:
        p.error("curriculum and matched-mixture are mutually exclusive")
    if args.steps < 1:
        p.error("--steps must be positive")
    torch.set_num_threads(1)
    rows = []
    modes = (("default", None), ("fixed", (32, 32)), ("multiscale", (2, 512)), ("split", (2, 512)))
    seed, alt = args.seed, args.swap_seed
    runs = [(mode, half, "original", seed, seed, seed) for mode, half in modes]
    if alt is not None:
        runs = [
            ("fixed", (32, 32), "control", seed, seed, seed),
            ("fixed", (32, 32), "init", alt, seed, seed),
            # Each example batch uses data_seed + 1000 + index. Offset the
            # alternate range past both the original run and evaluation.
            ("fixed", (32, 32), "data", seed, seed + args.steps + 12000 + abs(alt - seed), seed),
            ("fixed", (32, 32), "order", seed, seed, alt),
        ]
        if args.fresh_arm:
            fresh = seed + args.steps + 12000 + abs(alt - seed)
            init = alt if args.fresh_arm == "data_init" or args.memory_probe == "reverse" else seed
            runs = [("fixed", (32, 32), args.fresh_arm, init, fresh, seed)]
    for mode, half, arm, init_seed, data_seed, order_seed in runs:
        torch.manual_seed(init_seed)
        rng = torch.Generator().manual_seed(data_seed + 1000)
        model = ScalableANC(64, 2, 8, 8, vocab=96).use_memory_backend("chunked")
        if mode == "split":
            for block in model.blocks:
                old = block.memory
                new = SplitRetentionMemory(64, 8, 8)
                new.load_state_dict(old.state_dict())
                block.memory = new
        if half:
            model.initialize_memory_retention(*half)
        if args.component:
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                torch.manual_seed(alt)
                donor = ScalableANC(64, 2, 8, 8, vocab=96).use_memory_backend("chunked")
                donor.initialize_memory_retention(*half)
                source = dict(donor.named_parameters())
                copied = []
                for name, param in model.named_parameters():
                    parts = name.split(".")
                    group = parts[2] if parts[0] == "blocks" else parts[0]
                    if group in ("input", "output"):
                        group = "projections"
                    if group == args.component:
                        param.copy_(source[name])
                        copied.append(name)
                if not copied:
                    raise RuntimeError("empty donor group")
        if args.memory_probe:
            donor_seed = seed if args.memory_probe == "reverse" else alt
            memory_copied = memory_probe(model, half, donor_seed, args.memory_probe)
            if args.memory_probe in ("lag1", "lag2"):
                lag = int(args.memory_probe[-1])
                for block in model.blocks:
                    mem = block.memory
                    mem.project.register_forward_hook(lag_key_projection(mem.key_dim, lag))
            curve = []
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        start = time.perf_counter()
        positions = 0
        schedule = torch.arange(args.steps)
        if args.matched_mixture:
            schedule = schedule[torch.randperm(args.steps, generator=torch.Generator().manual_seed(order_seed + 2000))]
        for step in range(args.steps):
            index = int(schedule[step])
            facts = 4 if not (args.curriculum or args.matched_mixture) else (2, 4, 8)[min(2, 3 * index // args.steps)]
            delays = (0, 8, 32) if not (args.curriculum or args.matched_mixture) else (0, 8, 32, 128)
            # Bind samples to schedule indices so shuffled and ordered curricula
            # see exactly the same examples, differing only in presentation order.
            sample_rng = torch.Generator().manual_seed(data_seed + 1000 + index) if (args.curriculum or args.matched_mixture) else rng
            x, y = batch(sample_rng, 16, facts, delays[index % len(delays)])
            positions += x.numel()
            logits, _ = model(x)
            loss = F.cross_entropy(logits[:, -1], y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if args.memory_probe and ((step + 1) % 250 == 0 or step == 0):
                curve.append({"step": step+1, "loss": float(loss.detach()), "grad_norm": float(grad_norm)})
        elapsed = time.perf_counter() - start
        model.eval()
        scores = {}
        with torch.no_grad():
            for facts in (4, 8, 16):
                for delay in (0, 8, 32, 128, 256):
                    g = torch.Generator().manual_seed(args.seed + 9000 + facts * 100 + delay)
                    correct = 0
                    for _ in range(8):
                        x, y = batch(g, 32, facts, delay)
                        logits, _ = model(x)
                        correct += int((logits[:, -1].argmax(-1) == y).sum())
                    scores[f"{facts}:{delay}"] = correct / 256
            if args.memory_probe:
                paired = paired_query_scores(model, args.paired_eval_seed)
        rows.append({"mode": mode, "seed": args.seed, "steps": args.steps,
                     "parameters": sum(p.numel() for p in model.parameters()),
                     "seconds": elapsed, "curriculum": args.curriculum, "matched_mixture": args.matched_mixture,
                     "training_positions": positions, "accuracy": scores})
        if args.memory_probe:
            rows[-1].update(probe=args.memory_probe, donor_seed=donor_seed,
                            copied=memory_copied, paired_query=paired, curve=curve,
                            paired_eval_seed=args.paired_eval_seed)
        if alt is not None:
            rows[-1].update(arm=arm, init_seed=init_seed, data_seed=data_seed,
                            order_seed=order_seed, eval_seed=seed)
            if args.component:
                rows[-1].update(component=args.component, donor_seed=alt, copied=copied)
            mean = sum(scores.values()) / len(scores)
            rows[-1]["macro_accuracy"] = mean
            if not args.fresh_arm:
                rows[-1]["delta_vs_control_pp"] = 100 * (mean - rows[0]["macro_accuracy"])
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
