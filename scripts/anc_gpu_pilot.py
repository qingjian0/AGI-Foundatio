"""Run ANC competition on an explicitly provisioned CUDA notebook."""
import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--scalable", action="store_true")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--group-dim", type=int, default=8)
    p.add_argument("--memory-dim", type=int, default=8)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback prohibited")
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    props = torch.cuda.get_device_properties(0)
    hardware = {"gpu": props.name, "memory_bytes": props.total_memory,
                "torch": str(torch.__version__), "cuda": torch.version.cuda}
    print(json.dumps(hardware), flush=True)
    if args.scalable:
        out.mkdir(parents=True)
        (out / "hardware.json").write_text(json.dumps(hardware, indent=2))
        for seed in (17, 29, 43):
            for backend in ("autograd", "serial-adjoint"):
                name = f"{backend}-{seed}"
                with (out / f"{name}.json").open("w") as report:
                    subprocess.run([sys.executable, "-m", "scripts.train_anc_local",
                                    "--text", args.text, "--checkpoint", str(out / f"{name}.pt"),
                                    "--architecture", "scalable", "--backend", backend,
                                    "--width", str(args.width), "--layers", str(args.layers),
                                    "--group-dim", str(args.group_dim), "--memory-dim", str(args.memory_dim),
                                    "--device", "cuda:0", "--steps", str(args.steps),
                                    "--seed", str(seed), "--length", "128", "--batch", "4"],
                                   stdout=report, check=True)
        pairs = []
        for seed in (17, 29, 43):
            a, b = [json.loads((out / f"{backend}-{seed}.json").read_text())
                    for backend in ("autograd", "serial-adjoint")]
            for key in ("step", "parameters", "corpus_sha256"):
                if a[key] != b[key]:
                    raise ValueError(f"unmatched comparison: {key}")
            for report in (a, b):
                if not all(math.isfinite(report[k]) for k in
                           ("validation_final_bits_per_byte", "training_bytes_per_second")):
                    raise ValueError("nonfinite comparison")
                if report["training_bytes_per_second"] <= 0:
                    raise ValueError("invalid throughput")
            pairs.append({"seed": seed,
                          "bpb_delta": b["validation_final_bits_per_byte"] - a["validation_final_bits_per_byte"],
                          "speedup": b["training_bytes_per_second"] / a["training_bytes_per_second"]})
        summary = {"pairs": pairs,
                   "median_speedup": statistics.median(p["speedup"] for p in pairs),
                   "max_abs_bpb_delta": max(abs(p["bpb_delta"]) for p in pairs)}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)
        return
    subprocess.run([sys.executable, "-m", "scripts.anc_corpus_compete",
                    "--text", args.text, "--output", str(out),
                    "--device", "cuda:0", "--steps", str(args.steps),
                    "--length", "128", "--batch", "4"], check=True)
    (out / "hardware.json").write_text(json.dumps(hardware, indent=2))
    subprocess.run([sys.executable, "-m", "scripts.anc_competition_summary",
                    str(out / "results.json")], check=True)


if __name__ == "__main__":
    main()
