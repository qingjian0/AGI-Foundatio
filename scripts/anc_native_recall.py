"""Controlled native associative recall, random initialization, no slot oracle."""
import argparse
import json
import time
from pathlib import Path

import torch

from agi_ai.anc_scalable import ScalableANC


def sample(rng, batch, facts):
    keys = torch.rand(batch, 32, generator=rng).argsort(dim=1)[:, :facts] + 1
    values = torch.randint(64, 96, (batch, facts), generator=rng)
    query = torch.randint(facts, (batch, 1), generator=rng)
    seq = torch.cat((torch.stack((keys, values), dim=-1).flatten(1),
                     torch.full((batch, 1), 127), keys.gather(1, query)), dim=1)
    return seq, values.gather(1, query).squeeze(1)


@torch.no_grad()
def exhaustive_recall(model, seed, facts, device, tables=32):
    """Query every key independently from identical prefixes."""
    rng = torch.Generator().manual_seed(90000 + seed)
    keys = torch.rand(tables, 32, generator=rng).argsort(dim=1)[:, :facts] + 1
    values = torch.randint(64, 96, (tables, facts), generator=rng)
    prefix = torch.cat((torch.stack((keys, values), -1).flatten(1),
                        torch.full((tables, 1), 127)), 1)
    _, state = model(prefix.to(device))
    correct = []
    for i in range(facts):
        logits, _ = model(keys[:, i:i+1].to(device), state)
        correct.append(logits[:, -1].argmax(-1).cpu() == values[:, i])
    hits = torch.stack(correct, 1)
    return {"exhaustive_correct": int(hits.sum()),
            "exhaustive_total": hits.numel(),
            "perfect_tables": int(hits.all(1).sum()),
            "tables": tables,
            "position_correct": hits.sum(0).tolist()}


def shared_query_logits(model, x, q):
    """Compute each table prefix once; gradients sum through expanded states."""
    if q == 1:
        return model(x)[0][:, -1]
    tables = x.shape[0] // q
    _, state = model(x.reshape(tables, q, -1)[:, 0, :-1])
    expanded = tuple(tuple(None if v is None else v.repeat_interleave(q, dim=0)
                           for v in layer) for layer in state)
    return model(x[:, -1:], expanded)[0][:, -1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir", type=Path, default=None)
    p.add_argument("--memory-dim", type=int, default=8)
    p.add_argument("--memory-kind", choices=("stable","rls","residual","diagonal"), default="stable")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--device", default="cpu")
    p.add_argument("--curriculum", action="store_true")
    p.add_argument("--shared-prefix", action="store_true")
    p.add_argument("--fixed-tables", action="store_true", help="Preserve 16 independent tables per update")
    p.add_argument("--queries", type=int, default=1, help="Queries per independently sampled table; fixed total queries per update")
    p.add_argument("--max-facts", type=int, choices=(4,8,16,32), default=4)
    args = p.parse_args()
    if args.queries not in (1,2,4,8,16,32) or (args.queries == 32 and not args.fixed_tables):
        p.error("--queries must divide 16, or be 32 with --fixed-tables")
    torch.set_num_threads(1)
    for seed in (17, 29, 43):
        for mode in ("none", "stateless", "full"):
            control = mode == "stateless"
            torch.manual_seed(seed)
            rng = torch.Generator().manual_seed(seed)
            model = ScalableANC(32, 2, 8, 0 if mode == "none" else args.memory_dim).use_serial_adjoint().to(args.device)
            for block in model.blocks:
                if block.memory is not None:
                    block.memory.stateless_control = control
                    block.memory.rls_memory = args.memory_kind == 'rls' and mode == 'full'
                    block.memory.diagonal_memory = args.memory_kind == 'diagonal' and mode == 'full'
                    block.memory.residual_write = args.memory_kind == 'residual' and mode == 'full'
            with torch.no_grad():
                _, probe = model(torch.zeros(1, 2, dtype=torch.long, device=args.device))
                for block, (_, mem) in zip(model.blocks, probe, strict=True):
                    if mode == 'none':
                        assert mem is None
                    elif args.memory_kind == 'diagonal' and mode == 'full':
                        assert mem.shape == (1, args.memory_dim, args.memory_dim + 1) and mem.dtype == torch.float64
                    elif args.memory_kind == 'rls' and mode == 'full':
                        assert mem.shape == (1, args.memory_dim, 2 * args.memory_dim) and mem.dtype == torch.float64
                    else:
                        assert mem.shape == (1, args.memory_dim, args.memory_dim) and mem.dtype == torch.float32
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            supervised = processed = sampled_tables = 0
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            started = time.perf_counter()
            for step in range(args.steps):
                levels = [n for n in (1,2,4,8,16,32) if n <= args.max_facts]
                facts = levels[min(len(levels)-1, step * len(levels) // args.steps)] if args.curriculum else args.max_facts
                q = min(args.queries, facts)
                if q == 1:
                    x, y = sample(rng, 16, facts)
                else:
                    tables = 16 if args.fixed_tables else 16 // q
                    keys = torch.rand(tables, 32, generator=rng).argsort(dim=1)[:, :facts] + 1
                    values = torch.randint(64, 96, (tables, facts), generator=rng)
                    indices = torch.rand(tables, facts, generator=rng).argsort(dim=1)[:, :q]
                    prefix = torch.cat((torch.stack((keys, values), -1).flatten(1), torch.full((tables, 1), 127)), 1)
                    x = torch.cat((prefix[:, None, :].expand(-1, q, -1), keys.gather(1, indices).unsqueeze(-1)), -1).flatten(0, 1)
                    y = values.gather(1, indices).flatten()
                supervised += x.shape[0]
                sampled_tables += x.shape[0] // q
                processed += (x.shape[0] // q) * (x.shape[1] - 1) + x.shape[0] if args.shared_prefix else x.numel()
                opt.zero_grad()
                logits = shared_query_logits(model, x.to(args.device), q if args.shared_prefix else 1)
                loss = torch.nn.functional.cross_entropy(logits, y.to(args.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if args.checkpoint_dir is not None:
                args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                target = args.checkpoint_dir / f"{args.memory_kind}-{args.memory_dim}-{seed}-{mode}.pt"
                temporary = target.with_suffix(".tmp")
                torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                            "seed": seed, "mode": mode, "step": args.steps,
                            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                            "rng": rng.get_state(),
                            "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else None}, temporary)
                temporary.replace(target)
                restored = torch.load(target, map_location="cpu", weights_only=True)
                assert restored["step"] == args.steps
                assert restored["seed"] == seed and restored["mode"] == mode
                for name, tensor in model.state_dict().items():
                    assert torch.equal(tensor.detach().cpu(), restored["model"][name]), name
                assert torch.equal(restored["rng"], rng.get_state())
                del restored
            model.eval()
            with torch.no_grad():
                for facts in ((1, 2, 4, 8, 16, 32) if args.max_facts == 32 else (1, 2, 4, 8, 16)):
                    val = torch.Generator().manual_seed(10000 + seed)
                    correct = 0
                    for _ in range(8):
                        x, y = sample(val, 32, facts)
                        logits, _ = model(x.to(args.device))
                        correct += int((logits[:, -1].argmax(-1).cpu() == y).sum())
                    print(json.dumps({"seed": seed, "mode": mode, "memory_kind": args.memory_kind if mode == "full" else mode, "stateless": control,
                                      "memory_dim": args.memory_dim if mode != "none" else 0,
                                      "parameters": sum(p.numel() for p in model.parameters()),
                                      "state_bytes": sum(m.numel()*m.element_size() for _,m in probe if m is not None),
                                      "facts": facts, "correct": correct, "total": 256,
                                      "steps": args.steps, "curriculum": args.curriculum, "max_facts": args.max_facts, "queries": args.queries, "shared_prefix": args.shared_prefix,
                                      "fixed_tables": args.fixed_tables, "supervised_queries": supervised,
                                      "sampled_tables": sampled_tables, "processed_tokens": processed,
                                      "training_seconds": elapsed,
                                      **exhaustive_recall(model, seed, facts, args.device)}), flush=True)


if __name__ == "__main__":
    main()
