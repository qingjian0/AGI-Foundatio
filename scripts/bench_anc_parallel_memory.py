"""Matched serial/parallel native memory benchmark."""
import argparse
import copy
import json
import statistics
import time

import torch

from agi_ai.anc_stable_memory import StableMemory


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    device = torch.device(args.device)
    ref = StableMemory(32, 8, 8).to(device)
    candidate = copy.deepcopy(ref)
    candidate.parallel_scan = True
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    for length in (32, 128, 512, 2048):
        x = torch.randn(2, length, 32, device=device)
        with torch.no_grad():
            torch.testing.assert_close(ref(x)[0], candidate(x)[0], atol=2e-5, rtol=2e-4)
        timings = [[], []]
        for repeat in range(6):
            for index in (0,1) if repeat % 2 == 0 else (1,0):
                model = (ref,candidate)[index]
                model.zero_grad(set_to_none=True)
                sync()
                start = time.perf_counter()
                y,s = model(x)
                (y.square().mean()+s.square().mean()).backward()
                sync()
                if repeat:
                    timings[index].append(time.perf_counter()-start)
        a,b = map(statistics.median,timings)
        print(json.dumps({"length":length,"device":str(device),"serial_seconds":a,
                          "parallel_seconds":b,"speedup":a/b}),flush=True)


if __name__ == "__main__":
    main()
