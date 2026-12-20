"""Joint segment/rematerialization benchmark; no GPU claims on CPU."""
import argparse
import gc
import json
import statistics
import time

import torch
from native_selective_remat import execute


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--length", type=int, default=1025)
    p.add_argument("--dim", type=int, default=16)
    p.add_argument("--budget-mib", type=float, default=float("inf"))
    p.add_argument("--repeats", type=int, default=3)
    opt = p.parse_args()
    if opt.repeats < 1:
        p.error("repeats must be positive")
    cuda = opt.device == "cuda"
    torch.set_num_threads(1)
    torch.manual_seed(17)
    kw = {"device": opt.device, "dtype": torch.float64}
    q,k,v = [torch.randn(1,opt.length,opt.dim,**kw) for _ in range(3)]
    k = torch.nn.functional.normalize(k,dim=-1)
    b = torch.rand(1,opt.length,**kw)
    a = .95+.05*torch.rand_like(b)
    s = torch.randn(1,opt.dim,opt.dim,**kw)
    args = [x.requires_grad_() for x in (q,k,v,b,a,s)]
    def sync():
        if cuda: torch.cuda.synchronize()
    def step(c, blocks, mode):
        y,h = execute(args,c,blocks,mode)
        g = torch.autograd.grad(y.square().mean()+h.square().mean(),args)
        return y,h,*g
    ref = tuple(x.detach().cpu() for x in step(32,16,"none"))
    rows = []
    for c in (16,32,64):
        for blocks in (4,16):
            for mode in ("none","full","solve","matmul"):
                times, peaks = [], []
                try:
                    out = step(c,blocks,mode)
                    for x,z in zip(ref,out):
                        torch.testing.assert_close(x,z.detach().cpu(),atol=1e-8,rtol=1e-8)
                    del out
                    for _ in range(opt.repeats):
                        gc.collect()
                        sync()
                        if cuda: torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter()
                        out = step(c,blocks,mode)
                        sync()
                        times.append(time.perf_counter()-start)
                        if cuda: peaks.append(torch.cuda.max_memory_allocated()/2**20)
                        del out
                except torch.cuda.OutOfMemoryError:
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(json.dumps({"c": c,"blocks": blocks,"mode": mode,"status": "oom"}),flush=True)
                    continue
                row = {"c": c,"blocks": blocks,"mode": mode,"seconds": statistics.median(times),
                           "peak_allocated_mib": max(peaks) if peaks else None,
                           "tokens_per_second": opt.length/statistics.median(times)}
                rows.append(row)
                print(json.dumps(row),flush=True)
    feasible = [r for r in rows if (r["peak_allocated_mib"] is not None and r["peak_allocated_mib"] <= opt.budget_mib) or (not cuda and opt.budget_mib == float("inf"))]
    print(json.dumps({"device": opt.device,"torch_version": torch.__version__,"winner": min(feasible,key=lambda r:r["seconds"]) if feasible else None}),flush=True)

if __name__ == "__main__":
    main()
