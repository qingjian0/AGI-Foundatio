"""Run ANC competition on an explicitly provisioned CUDA notebook."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=500)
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
    subprocess.run([sys.executable, "-m", "scripts.anc_corpus_compete",
                    "--text", args.text, "--output", str(out),
                    "--device", "cuda:0", "--steps", str(args.steps),
                    "--length", "128", "--batch", "4"], check=True)
    (out / "hardware.json").write_text(json.dumps(hardware, indent=2))
    subprocess.run([sys.executable, "-m", "scripts.anc_competition_summary",
                    str(out / "results.json")], check=True)


if __name__ == "__main__":
    main()
