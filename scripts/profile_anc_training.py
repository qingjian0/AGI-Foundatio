"""Profile actual full-model training operators; no synthetic speedup claims."""
import argparse

import torch

from agi_ai.anc_scalable import ScalableANC


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--memory", type=int, default=32)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    device = torch.device(a.device)
    model = ScalableANC(width=a.width,layers=2,group_dim=8,memory_dim=a.memory).to(device)
    model.use_memory_backend("chunked",64)
    ids = torch.randint(256,(1,a.length+1),device=device)
    def step():
        model.zero_grad(set_to_none=True)
        logits,_ = model(ids[:,:-1])
        torch.nn.functional.cross_entropy(logits.flatten(0,1),ids[:,1:].flatten()).backward()
    step()
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities,record_shapes=True,profile_memory=True) as prof:
        step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    print(prof.key_averages().table(sort_by="self_cpu_time_total",row_limit=30))
    prof.export_chrome_trace("anc-training-trace.json")

if __name__ == "__main__":
    main()
