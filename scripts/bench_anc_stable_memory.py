"""Compare reference and batched stable memory on identical weights and inputs."""
import argparse
import copy
import json
import statistics
import time

import torch
from torch.nn import functional as F

from agi_ai.anc_stable_memory import StableMemory, stable_memory_step


class Reference(StableMemory):
    def forward(self, x, state=None):
        if state is None:
            state = x.new_zeros(x.shape[0], self.key_dim, self.value_dim)
        k, q, d, v, w, b = self.project(x).split(
            (self.key_dim, self.key_dim, self.key_dim, self.value_dim, self.value_dim, 1), -1)
        reads = []
        for kt, qt, dt, vt, wt, bt in zip(*(z.unbind(1) for z in (k,q,d,v,w,b))):
            state = stable_memory_step(state, kt, vt, bt, wt, dt)
            reads.append(torch.einsum("bk,bkv->bv", F.normalize(qt, dim=-1), state))
        return self.output(torch.stack(reads, 1)), state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    for length in (32, 128, 512):
        fast = StableMemory(32, 8, 8).to(args.device).double()
        ref = Reference(32, 8, 8).to(args.device).double()
        ref.load_state_dict(copy.deepcopy(fast.state_dict()))
        x = torch.randn(4, length, 32, device=args.device, dtype=torch.double)
        def run(model, x=x):
            model.zero_grad(set_to_none=True)
            y, s = model(x)
            (y.square().mean() + s.square().mean()).backward()
            if x.is_cuda:
                torch.cuda.synchronize()
            return y.detach(), s.detach()
        a, b = run(ref), run(fast)
        for u, v in zip(a, b):
            torch.testing.assert_close(u, v, atol=1e-10, rtol=1e-9)
        for u, v in zip(ref.parameters(), fast.parameters()):
            torch.testing.assert_close(u.grad, v.grad, atol=1e-10, rtol=1e-9)
        times = {"reference": [], "optimized": []}
        for i in range(7):
            pair = [("reference", ref), ("optimized", fast)]
            for name, model in (pair if i % 2 == 0 else pair[::-1]):
                start = time.perf_counter()
                run(model)
                times[name].append(time.perf_counter() - start)
        med = {k: statistics.median(v) for k,v in times.items()}
        print(json.dumps({"length": length, "device": args.device, **med,
                          "speedup": med["reference"]/med["optimized"]}), flush=True)


if __name__ == "__main__":
    main()
