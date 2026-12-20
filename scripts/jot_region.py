"""Compare segment checkpoint schedules on identical FP64 inputs."""
import argparse
import json
import random
import statistics
import time

import torch
from jot_pareto import frontier, select
from native_gated_pipeline import pipeline
from native_selective_remat import execute


def region(xs, mode):
    if mode != "tail":
        return execute(xs, 32, 16, mode)
    # Avoid checkpoint dispatch on the final partial segment only.
    cut = xs[0].size(1) // 512 * 512
    if not cut or cut == xs[0].size(1):
        return execute(xs, 32, 16, "full" if cut else "none")
    prefix, state = execute([x[:, :cut] for x in xs[:-1]] + [xs[-1]], 32, 16, "full")
    tail, state = execute([x[:, cut:] for x in xs[:-1]] + [state], 32, 16, "none")
    return torch.cat((prefix, tail), 1), state


def step(xs, mode):
    y, h = pipeline(*xs, 32) if mode == "ref" else region(xs, mode)
    grads = torch.autograd.grad(y.square().mean() + h.square().mean(), xs)
    return tuple(x.detach() for x in (y, h, *grads))


def run(args):
    torch.set_num_threads(1)
    gpu = args.device == "cuda"
    sync = torch.cuda.synchronize if gpu else lambda: None
    modes = ["none", "full", "tail", "solve"]
    times = {m: [] for m in modes}
    peaks = {m: [] for m in modes}
    for seed in (17, 29, 43):
        torch.manual_seed(seed)
        rng = random.Random(seed)
        t, d = args.length, args.dim
        q, k, v = torch.randn(3, 1, t, d, dtype=torch.float64)
        b = torch.rand(1, t, dtype=q.dtype)
        raw = [q, torch.nn.functional.normalize(k, dim=-1), v, b,
               .95 + .05 * torch.rand_like(b), torch.randn(1, d, d, dtype=q.dtype)]
        cpu = [x.requires_grad_() for x in raw]
        ref = step(cpu, "ref")
        xs = [x.detach().to(args.device).requires_grad_() for x in cpu]
        for m in modes:
            torch.testing.assert_close(tuple(x.cpu() for x in step(xs, m)), ref,
                                       atol=1e-8, rtol=1e-8)
        for _ in range(5):
            rng.shuffle(modes)
            for m in modes:
                sync()
                if gpu:
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                out = step(xs, m)
                sync()
                times[m].append(time.perf_counter() - start)
                if gpu:
                    peaks[m].append(torch.cuda.max_memory_allocated() / 2**20)
                del out
        del xs
    rows = [{"mode": m, "seconds": statistics.median(times[m]),
                 "peak_allocated_mib": max(peaks[m], default=None), "samples": times[m]}
            for m in sorted(modes)]
    for row in rows:
        print(json.dumps(row))
    print(json.dumps({"length": args.length, "dim": args.dim, "device": args.device,
                          "torch": torch.__version__, "gpu": torch.cuda.get_device_name() if gpu else None,
                          "median_ms": {r["mode"]: 1000*r["seconds"] for r in rows},
                          "frontier": frontier(rows), "winner": select(rows, args.budget_mib)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--length", type=int, default=1025)
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--budget-mib", type=float, default=float("inf"))
    run(parser.parse_args())
