"""Calibrate an exact SSR policy before a small native optimizer-step pilot."""
import argparse
import gc
import json
import math
import statistics
import time

import torch

from native_selective_remat import execute


def trial(seed, length, dim, window, mode, device, dtype, verify):
    cpu_generator = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.randn(shape, generator=cpu_generator, dtype=dtype).to(device)

    q, k, v = [rand(1, length, dim) for _ in range(3)]
    k = torch.nn.functional.normalize(k, dim=-1)
    b, a = rand(1, length), rand(1, length)
    hidden = rand(1, dim, dim) * 0.05
    weights = [torch.nn.Parameter(x) for x in (q, k, v, b, a, hidden)]
    target = rand(1, length, dim)
    opt = torch.optim.AdamW(weights, lr=1e-3, foreach=False)
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    def step():
        opt.zero_grad(set_to_none=True)
        y, h = execute((weights[0], weights[1], weights[2], weights[3].sigmoid(),
                        0.95 + 0.05 * weights[4].sigmoid(), weights[5]), 32, window, mode)
        loss = (y - target).square().mean() + h.square().mean()
        loss.backward()
        opt.step()
        return y, h, loss

    step()  # Populate AdamW moments before measuring a steady-state iteration.
    opt.zero_grad(set_to_none=True)
    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    start_allocated = torch.cuda.memory_allocated(device) if cuda else None
    start_reserved = torch.cuda.memory_reserved(device) if cuda else None
    start = time.perf_counter()
    y, h, loss = step()
    sync()
    elapsed = time.perf_counter() - start
    allocated = torch.cuda.max_memory_allocated(device) if cuda else None
    reserved = torch.cuda.max_memory_reserved(device) if cuda else None
    # Correctness transfers are outside the timed and allocator-measured step.
    value = float(loss.detach())
    if not math.isfinite(value):
        raise ValueError("Nonfinite loss")
    snapshots = tuple(x.detach().cpu().clone() for x in
                      (y, h, *(p.grad for p in weights), *weights)) if verify else ()
    return elapsed, allocated, reserved, start_allocated, start_reserved, value, snapshots


def select(rows, limit):
    feasible = [x for x in rows if limit is None or
                (x["peak_allocated_bytes"] is not None and x["peak_allocated_bytes"] <= limit)]
    if not feasible:
        raise ValueError("No candidate meets the measured allocated-memory budget")
    return min(feasible, key=lambda x: (x["median_step_seconds"], x["mode"], x["window"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--length", type=int, default=513)
    p.add_argument("--dim", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-allocated-mib", type=float)
    a = p.parse_args()
    if min(a.length, a.dim, a.repeats) < 1:
        p.error("length, dim and repeats must be positive")
    if a.max_allocated_mib is not None and (a.device != "cuda" or
            not math.isfinite(a.max_allocated_mib) or a.max_allocated_mib <= 0):
        p.error("An allocated-memory budget requires CUDA and a positive finite value")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA required but unavailable; no fallback")
    torch.set_num_threads(1)
    device = torch.device(a.device)
    dtype = torch.float32 if device.type == "cuda" else torch.float64
    tol = 2e-4 if device.type == "cuda" else 1e-8

    def run(seed, window, mode, verify):
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return trial(seed, a.length, a.dim, window, mode, device, dtype, verify)

    def compare(base, candidate):
        if not math.isclose(base[5], candidate[5], rel_tol=tol, abs_tol=tol):
            raise ValueError("Loss mismatch")
        for x, y in zip(base[6], candidate[6], strict=True):
            torch.testing.assert_close(x, y, atol=tol, rtol=tol)

    eager = run(17, 16, "none", True)
    rows = []
    for mode, window in (("none", 16), *((m, w) for m in ("full", "solve", "matmul") for w in (4, 16))):
        try:
            compare(eager, run(17, window, mode, True))
            samples = [run(17, window, mode, False) for _ in range(a.repeats)]
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or mode == "none":
                raise
            print(json.dumps({"status": "cuda_oom", "mode": mode, "window": window}), flush=True)
            continue
        def max_known(i):
            return max(s[i] for s in samples) if device.type == "cuda" else None
        rows.append({"mode": mode, "window": window,
                     "median_step_seconds": statistics.median(s[0] for s in samples),
                     "peak_allocated_bytes": max_known(1), "peak_reserved_bytes": max_known(2),
                     "start_allocated_bytes": max_known(3), "start_reserved_bytes": max_known(4)})
    limit = None if a.max_allocated_mib is None else a.max_allocated_mib * 1024**2
    chosen = select(rows, limit)
    # Replay on another seed, and qualify the choice only at this tested shape.
    replay = run(29, chosen["window"], chosen["mode"], True)
    compare(run(29, 16, "none", True), replay)
    if limit is not None and replay[1] > limit:
        raise ValueError("Selected plan exceeds the budget on replay")
    print(json.dumps({"pilot": "JOT-omega", "device": a.device,
                      "device_name": torch.cuda.get_device_name(device) if a.device == "cuda" else None,
                      "torch": torch.__version__, "dtype": str(dtype), "length": a.length, "dim": a.dim,
                      "budget_allocated_bytes": limit, "verified_seed": 17, "replay_seed": 29,
                      "candidates": rows, "chosen": chosen, "replay_loss": replay[5],
                      "replay_peak_allocated_bytes": replay[1],
                      "replay_peak_reserved_bytes": replay[2],
                      "scope": "Exact scan-kernel warm AdamW iteration pilot; not end-to-end model training"},
                     allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
