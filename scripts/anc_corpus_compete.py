"""Run matched-token ANC corpus training; retain checkpoints and JSON evidence."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--architecture", choices=("base", "integral", "affine", "stable"))
    p.add_argument("--seed", type=int, choices=(17, 29, 43))
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--batch", type=int, default=4)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in ((args.seed,) if args.seed is not None else (17, 29, 43)):
        for arch in ((args.architecture,) if args.architecture else ("base", "integral", "affine", "stable")):
            checkpoint = out / f"{arch}-{seed}.pt"
            cmd = [sys.executable, "-m", "scripts.train_anc_local",
                   "--text", args.text, "--checkpoint", str(checkpoint),
                   "--architecture", arch, "--seed", str(seed),
                   "--device", args.device, "--steps", str(args.steps),
                   "--length", str(args.length), "--batch", str(args.batch)]
            run = subprocess.run(cmd, check=True, capture_output=True, text=True)
            record = json.loads(run.stdout.strip().splitlines()[-1])
            training_bytes = args.steps * args.length * args.batch
            record.update(
                seed=seed,
                checkpoint=str(checkpoint),
                # The model consumes UTF-8 bytes, so this is a byte count.
                training_bytes=training_bytes,
                # Keep the legacy field while downstream consumers migrate.
                training_tokens=training_bytes,
            )
            results.append(record)
            (out / "results.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
