"""Run matched-token ANC corpus training; retain checkpoints and JSON evidence."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path


def summarize_results(results):
    """Build evidence summaries using explicit byte counts, not legacy token names."""
    groups = {}
    for item in results:
        key = "/".join((item["architecture"], item["backend"], item["memory_backend"]))
        groups.setdefault(key, []).append(item)
    return {
        key: {
            "seeds": [row["seed"] for row in rows],
            "median_bpb": statistics.median(
                row["validation_final_bits_per_byte"] for row in rows
            ),
            "median_bytes_per_second": statistics.median(
                row["training_bytes_per_second"] for row in rows
            ),
            "parameters": rows[0]["parameters"],
            "corpus_sha256": rows[0]["corpus_sha256"],
            "eval_sha256": rows[0].get("eval_sha256"),
            "training_bytes_per_seed": rows[0]["training_bytes"],
        }
        for key, rows in groups.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", required=True)
    p.add_argument("--eval-text")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--architecture", choices=("base", "integral", "affine", "stable", "scalable"))
    p.add_argument("--unified", action="store_true")
    p.add_argument("--ridge-competition", action="store_true")
    p.add_argument("--frontier-competition", action="store_true")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--group-dim", type=int, default=8)
    p.add_argument("--memory-dim", type=int, default=8)
    p.add_argument("--seed", type=int, choices=(17, 29, 43))
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--memory-block-size", type=int, default=32)
    p.add_argument("--memory-filter", choices=("serial", "chunked", "rls", "diagonal", "diagonal-chunked"))
    p.add_argument("--backend-filter", choices=("autograd", "certified-adjoint", "serial-adjoint"))
    args = p.parse_args()
    if sum((args.unified, args.ridge_competition, args.frontier_competition)) > 1:
        p.error("select one competition suite")
    if (args.unified or args.ridge_competition or args.frontier_competition) and args.architecture not in (None, "scalable"):
        p.error("--unified requires scalable architecture")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in ((args.seed,) if args.seed is not None else (17, 29, 43)):
        variants = [( "scalable", b, m) for b in ("autograd", "certified-adjoint") for m in ("serial", "chunked")] if args.unified else [(a,"autograd","serial") for a in ((args.architecture,) if args.architecture else ("base","integral","affine","stable"))]
        if args.ridge_competition:
            variants = [("scalable", "autograd", m) for m in ("serial", "chunked", "rls", "diagonal", "diagonal-chunked")]
        if args.frontier_competition:
            variants = [("scalable", b, m) for b in ("autograd", "certified-adjoint") for m in ("chunked", "diagonal-chunked")]
        if args.backend_filter:
            variants = [v for v in variants if v[1] == args.backend_filter]
            if not variants:
                p.error("backend filter matches no candidate")
        if args.memory_filter:
            variants = [v for v in variants if v[2] == args.memory_filter]
            if not variants:
                p.error("memory filter matches no candidate")
        for arch, backend, memory in variants:
            checkpoint = out / f"{arch}-{backend}-{memory}-{seed}.pt"
            cmd = [sys.executable, "-m", "scripts.train_anc_local",
                   "--text", args.text, "--checkpoint", str(checkpoint),
                   "--architecture", arch, "--seed", str(seed),
                   "--backend", backend, "--memory-backend", memory,
                   "--width", str(args.width), "--layers", str(args.layers),
                   "--group-dim", str(args.group_dim), "--memory-dim", str(args.memory_dim),
                   "--device", args.device, "--steps", str(args.steps),
                   "--memory-block-size", str(args.memory_block_size),
                   "--length", str(args.length), "--batch", str(args.batch)]
            if args.eval_text:
                cmd.extend(["--eval-text", args.eval_text])
            run = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if run.returncode:
                (out / f"{arch}-{backend}-{memory}-{seed}.failure.log").write_text(run.stdout + "\n" + run.stderr)
                print(run.stderr, file=sys.stderr, flush=True)
                run.check_returncode()
            record = json.loads(run.stdout.strip().splitlines()[-1])
            training_bytes = args.steps * args.length * args.batch
            record.update(seed=seed, checkpoint=str(checkpoint),
                          width=args.width, layers=args.layers, group_dim=args.group_dim,
                          memory_dim=args.memory_dim, context_length=args.length, batch=args.batch,
                          training_bytes=training_bytes,
                          training_tokens=training_bytes)  # legacy byte-token alias
            results.append(record)
            (out / "results.json").write_text(json.dumps(results, indent=2))
            summary = summarize_results(results)
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
