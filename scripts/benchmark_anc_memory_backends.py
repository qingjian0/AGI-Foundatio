"""Compare complete model forward/backward on identical weights and tokens."""
import argparse
import copy
import json
import statistics
import time

import torch

from agi_ai.anc_scalable import ScalableANC


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--lengths", nargs="+", type=int, default=[128,512,2048])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--memory", type=int, default=16)
    a = p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    device = torch.device(a.device)
    base = ScalableANC(width=a.width,layers=2,group_dim=8,memory_dim=a.memory).to(device)
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    for length in a.lengths:
        ids = torch.randint(256,(1,length+1),device=device)
        reference = None
        for backend, block in [("serial",32),("chunked",16),("chunked",32),("chunked",64)]:
            model = copy.deepcopy(base).use_memory_backend(backend,block)
            times = []
            for i in range(a.repeats+1):
                model.zero_grad(set_to_none=True)
                sync()
                start = time.perf_counter()
                logits,_ = model(ids[:,:-1])
                loss = torch.nn.functional.cross_entropy(logits.flatten(0,1),ids[:,1:].flatten())
                loss.backward()
                sync()
                elapsed = time.perf_counter()-start
                if i:
                    times.append(elapsed)
            if reference is None:
                reference = (logits.detach(),[x.grad.detach().clone() for x in model.parameters()])
            else:
                torch.testing.assert_close(logits,reference[0],atol=2e-5,rtol=2e-4)
                for x,y in zip(model.parameters(),reference[1]):
                    torch.testing.assert_close(x.grad,y,atol=2e-5,rtol=2e-4)
            median = statistics.median(times)
            print(json.dumps({"device": str(device),"length": length,"backend": backend,"block": block,"parameters": sum(x.numel() for x in model.parameters()),"seconds": median,"tokens_per_second": length/median,"loss": loss.item(),"parity": True}),flush=True)

if __name__ == "__main__":
    main()
