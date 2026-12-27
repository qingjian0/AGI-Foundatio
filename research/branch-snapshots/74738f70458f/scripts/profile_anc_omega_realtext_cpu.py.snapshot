"""Bounded operator profile of the serial ANC reference on pinned CPython bytes."""
import hashlib
import json
import math
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile, record_function

from scripts import study_anc_omega_cpython_byte as pilot

CONTEXT = 128
OFFSETS = (128, 640, 1152)


def main():
    train = pilot.pinned(Path(sys.argv[1]), pilot.TRAIN)
    torch.set_num_threads(2)
    torch.manual_seed(pilot.SEED)
    _, candidate = pilot.evaluator.trainer.load_model_candidate(pilot.evaluator.MANIFEST)
    model = pilot.evaluator.trainer.build_training_model(candidate, activation_checkpoint_chunk_size=64)
    assert model.count_parameters() == 99_807_776
    semantics = model.parameter_manifest()
    assert semantics["solution"]["backend"] == "torch_serial"
    assert semantics["multi_timescale_memory"]["scan_strategy"] == "serial"
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, foreach=False)
    timed = []
    for step, offset in enumerate(OFFSETS):
        ids = torch.tensor(list(train[offset:offset+CONTEXT+1])).unsqueeze(0)
        assert ids.shape == (1, CONTEXT+1)
        x, y = ids[:, :-1], ids[:, 1:].flatten()

        def forward():
            return F.cross_entropy(model(x).reshape(-1, 256), y)

        opt.zero_grad(set_to_none=True)
        trace = step == len(OFFSETS)-1
        start = time.perf_counter()
        if trace:
            with profile(activities=[ProfilerActivity.CPU]) as prof:
                with record_function("anc_forward_and_loss"):
                    loss = forward()
                with record_function("anc_backward"):
                    loss.backward()
            timings = {"profile_capture_s": time.perf_counter()-start}
            rows = sorted(prof.key_averages(), key=lambda row: row.self_cpu_time_total, reverse=True)
            scope = {r.key: r.cpu_time_total for r in rows if r.key.startswith("anc_")}
            ops = [{"op": r.key, "calls": r.count, "self_cpu_us": r.self_cpu_time_total}
                   for r in rows if r.key.startswith("aten::")]
            assert scope.keys() == {"anc_forward_and_loss", "anc_backward"} and ops
        else:
            loss = forward()
            after_forward = time.perf_counter()
            loss.backward()
            timings = {"forward_loss_s": after_forward-start, "backward_s": time.perf_counter()-after_forward}
        before_adam = time.perf_counter()
        opt.step()
        timings["adamw_s"] = time.perf_counter()-before_adam
        assert math.isfinite(float(loss.detach()))
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())
        timed.append(timings)
    cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")), platform.machine())
    print(json.dumps(dict(
        study_only=True, formal_release=False, torch_version=str(torch.__version__), dtype="float32",
        device="cpu", cpu=cpu, threads=torch.get_num_threads(), seed=pilot.SEED,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        train_sha256=hashlib.sha256(train).hexdigest(), raw_offsets=OFFSETS,
        parameters=model.count_parameters(), sequence_bytes=CONTEXT, remat_chunk_bytes=64,
        step_timings=timed, first_adam_step_allocates_moments=True,
        profiled_scope_cpu_us=scope, top_exclusive_aten_cpu_events=ops[:12],
        total_exclusive_aten_cpu_us=sum(o["self_cpu_us"] for o in ops),
        process_peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    ), allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
