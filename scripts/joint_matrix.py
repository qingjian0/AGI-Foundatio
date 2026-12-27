"""Run independent CPU experiments concurrently, respecting checkpoint dependencies."""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    launcher = Path(__file__).with_name("research_routes.py")
    cores = ["omega", "scalable", "stable", "ridge", "a", "b", "c"]
    started = time.monotonic()

    def run(tag, seed, *opts):
        cmd = [sys.executable, str(launcher), "--joint", "--record", str(out / f"{tag}.json"),
               "--args", "--seed", str(seed), "--packed", "--out", str(out / tag), *opts]
        log = out / f"{tag}.log"
        with log.open("x", encoding="utf-8") as stream:
            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False)
        print("CORE_RUN", tag, log.read_text(encoding="utf-8"), flush=True)
        result.check_returncode()
        rows = [json.loads(line) for line in
                (out / tag / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
        metrics = {}
        for mode in ("plain", "direct", "replay"):
            subset = [r for r in rows if r["phase"] == "transfer" and r["mode"] == mode]
            if len(subset) != 4:
                raise ValueError(f"Incomplete transfer log for {tag} {mode}")
            metrics[mode] = {"verified": sum(r["verified"] for r in subset),
                             "steps": sum(r["steps"] for r in subset)}
        return metrics

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {str(s): pool.submit(run, str(s), s) for s in (17, 29, 43)}
        jobs["17"].result()
        jobs["resume"] = pool.submit(run, "resume", 17, "--resume", str(out / "17/joint.pt"))
        jobs["passive"] = pool.submit(run, "passive", 17, "--passive")
        for extra in (["mixer"], ["genesis"], ["mixer", "genesis"]):
            for seed in (17, 29, 43):
                name = "-".join([*extra, str(seed)])
                jobs[name] = pool.submit(run, name, seed, "--cores", *cores, *extra)
        results = {name: job.result() for name, job in jobs.items()}
    elapsed = time.monotonic() - started
    print("MATRIX", len(results), "runs", args.workers, "workers", round(elapsed, 2), "seconds")
    with (out / "matrix.json").open("x", encoding="utf-8") as stream:
        json.dump({"seconds": elapsed, "workers": args.workers, "runs": results}, stream, indent=2)


if __name__ == "__main__":
    main()
