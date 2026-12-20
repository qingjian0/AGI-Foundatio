"""Matched training trajectories on synthetic delayed-copy data."""
import argparse
import json
import statistics
import time

import torch
from jot_pareto import select
from jot_region import region
from torch import nn


def trial(mode, seed, args):
    torch.manual_seed(seed)
    gpu = args.device == "cuda"
    sync = torch.cuda.synchronize if gpu else lambda: None
    d = 16
    model = nn.ModuleList([nn.Embedding(32, d), nn.Linear(d, 3*d+2),
                           nn.Linear(d, 32)]).to(args.device, dtype=torch.float64)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, foreach=False)
    x = torch.randint(32, (1, args.length), device=args.device)
    state = torch.zeros(1, d, d, device=args.device, dtype=torch.float64)
    times, peaks, reserved, trace = [], [], [], []
    for i in range(8):
        opt.zero_grad(set_to_none=True)
        sync()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        q, k, v, b, a = model[1](model[0](x)).split([d,d,d,1,1], -1)
        y, h = region([q, nn.functional.normalize(k, dim=-1), v,
                       b.squeeze(-1).sigmoid(), .95+.05*a.squeeze(-1).sigmoid(), state], mode)
        loss = nn.functional.cross_entropy(model[2](y[:, 8:]).flatten(0,1), x[:, :-8].flatten())
        loss.backward()
        opt.step()
        sync()
        elapsed = time.perf_counter() - start
        if i >= 2:
            times.append(elapsed)
            if gpu:
                peaks.append(torch.cuda.max_memory_allocated()/2**20)
                reserved.append(torch.cuda.max_memory_reserved()/2**20)
        trace.append((loss.item(), [p.grad.detach().cpu().clone() for p in model.parameters()],
                      [p.detach().cpu().clone() for p in model.parameters()]))
        del q, k, v, a, b, y, h, loss
    return trace, times, peaks, reserved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=1409)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    parser.add_argument("--budget-mib", type=float, default=float("inf"))
    args = parser.parse_args()
    if args.length <= 8:
        parser.error("length must exceed delay")
    torch.set_num_threads(1)
    modes = ["none", "full", "tail"]
    data = {m: ([], [], []) for m in modes}
    for i, seed in enumerate((17,29,43)):
        traces = {}
        for m in modes[i:] + modes[:i]:
            if args.device == "cuda":
                torch.cuda.empty_cache()
            traces[m], *metrics = trial(m, seed, args)
            for bucket, values in zip(data[m], metrics):
                bucket.extend(values)
        for m in modes:
            torch.testing.assert_close(traces[m], traces["none"], atol=1e-8, rtol=1e-8)
        print(json.dumps({"seed": seed, "losses": [r[0] for r in traces["none"]]}))
    rows = [{"mode": m, "seconds": statistics.median(t), "peak_allocated_mib": max(p, default=None),
                 "peak_reserved_mib": max(r, default=None)} for m,(t,p,r) in data.items()]
    print(json.dumps({"length": args.length, "device": args.device, "rows": rows,
                          "winner": select(rows,args.budget_mib)}))


if __name__ == "__main__":
    main()
