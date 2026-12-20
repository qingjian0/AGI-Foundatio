"""Run measured paired CPython eager/remat and resume parity on an explicit device."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys

import torch


def main():
    p = argparse.ArgumentParser()
    for key in ("repo", "archive", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--sequence", type=int, default=128, choices=range(2,2049), metavar="2..2048")
    p.add_argument("--warmup", type=int, default=2)
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; no CPU fallback")
    if args.steps % 2 or not 0 <= args.warmup < args.steps//2:
        raise SystemExit("Even steps and warmup lower than each half are required")
    args.out.mkdir(parents=True, exist_ok=False)
    # CPU gate stays exact. CUDA limits are a future acceptance criterion,
    # not a statement about devices or kernels not yet tested.
    atol, rtol, bpb_atol = ((0., 0., 0.) if args.device == "cpu" else (1e-6, 1e-4, 1e-6))
    scripts = Path(__file__).resolve().parent
    base = ("--repo", str(args.repo.resolve()), "--archive", str(args.archive.resolve()))
    terms = (("eager", False), ("eager", True),
             ("block-nonreentrant-v1", False), ("block-nonreentrant-v1", True))
    reference = None
    records = {}
    for policy, uninterrupted in terms:
        label = policy + ("-uninterrupted" if uninterrupted else "-resumed")
        run = args.out / label
        extra = ["--uninterrupted"] if uninterrupted else []
        subprocess.run([sys.executable, str(scripts/"run_native_cpython_pilot.py"),
                        *base, "--out", str(run), "--device", args.device,
                        "--seed", "17", "--steps", str(args.steps), "--reversible",
                        "--paired-block-policy", policy, "--profile-optimizer",
                        "--profile-warmup-steps", str(args.warmup), "--profile-sequence", str(args.sequence), *extra], check=True)
        subprocess.run([sys.executable, str(scripts/"evaluate_native_realtext.py"),
                        *base, "--training-output", str(run),
                        "--report", str(run/"eval.json"), "--profiled-trainer",
                        "--paired-block-policy", policy], check=True)
        info = json.loads((run/"run.json").read_text())
        score = json.loads((run/"eval.json").read_text())
        weights_file = run/"model-weights-fp32.pt"
        weights = torch.load(weights_file, weights_only=True, map_location="cpu")
        metric = score["eval_combined_bits_per_byte"]
        provenance = {k: info[k] for k in (
            "trainer_sha", "source_archive_sha256", "splits", "tokenizer_sha256",
            "tokenizer_profile_sha256", "seed", "steps", "tokens_seen", "validation_nll_before")}
        assert (info["device"], info["sequence_length"], info["tokens_seen"]) == (
            args.device, args.sequence, args.steps*(args.sequence-1))
        assert not info["test_evaluated"]
        assert info["rematerialization_policy"] == policy and info["uninterrupted"] == uninterrupted
        assert not score["sealed_test_scored"]
        immutable_eval = [{"path": d["path"], "excerpt_sha256": d["excerpt_sha256"],
                           "bytes": d["bytes"], "pieces": d["pieces"], "windows": d["windows"]}
                          for d in score["eval_documents"]]
        profiles = info["optimizer_profiles"]
        assert len(profiles) == (1 if uninterrupted else 2), profiles
        for i, data in enumerate(profiles):
            span = args.steps if uninterrupted else args.steps//2
            assert len(data["rows"]) == span-args.warmup and data["targets_per_second"] > 0
            assert data["device"] == args.device and data["policy"] == policy and data["sequence"] == args.sequence
            assert data["segment_start"] == i*span and data["resume"] == (i != 0)
            for row in data["rows"]:
                if args.device == "cpu":
                    assert all(row[k] is None for k in ("peak_allocated_bytes","peak_reserved_bytes"))
                else:
                    assert 0 < row["allocated_before_bytes"] <= row["peak_allocated_bytes"] <= row["peak_reserved_bytes"]
        maxima = 0.
        if reference is None:
            reference = (provenance, immutable_eval, metric, weights)
        else:
            refp, refe, refbp, refw = reference
            # GPU baseline loss is a diagnostic; same seed does not imply
            # bitwise equivalence of separate device runs for all kernels.
            if args.device == "cuda":
                refp = {k:v for k,v in refp.items() if k != "validation_nll_before"}
                provenance = {k:v for k,v in provenance.items() if k != "validation_nll_before"}
            assert provenance == refp and immutable_eval == refe
            assert abs(metric-refbp) <= bpb_atol, (metric,refbp)
            assert weights.keys() == refw.keys()
            for name, t in weights.items():
                torch.testing.assert_close(t, refw[name], atol=atol, rtol=rtol, msg=name)
                maxima = max(maxima, float((t-refw[name]).abs().max()))
        records[label] = dict(bits_per_byte=metric, max_abs_parameter_diff_from_eager_resume=maxima,
                              tensor_count=len(weights), profiles=profiles)
        del weights
        gc.collect()
        weights_file.unlink()
        (run/"checkpoint.pt").unlink()
    summary = dict(device=args.device, parameter_atol=atol, parameter_rtol=rtol,
                   bpb_atol=bpb_atol, results=records, steps=args.steps,
                   scope="CPU correctness or device-specific warmed optimizer profile; no distributed throughput claim")
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({k:[v["bits_per_byte"],v["max_abs_parameter_diff_from_eager_resume"]]
                      for k,v in records.items()},indent=2))


if __name__ == "__main__":
    main()
