"""Exercise the real tiny trainer CLI with a fresh process for each segment."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_flat_batch_rng_survives_checkpoint_resume(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA runner")
    root = Path(__file__).resolve().parents[1]
    tokens = tmp_path / "tokens.pt"
    torch.save(torch.arange(256, dtype=torch.long), tokens)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")

    def run(checkpoint, steps, *extra):
        completed = subprocess.run(
            [
                sys.executable,
                str(root / "scripts/pretrain_lm100m.py"),
                "--tokens", str(tokens), "--tokens-format", "torch",
                "--checkpoint", str(checkpoint), "--device", device,
                "--small-model", "--batch-size", "2", "--sequence-length", "16",
                "--steps", str(steps), "--total-steps", "4", *extra,
            ],
            cwd=root,
            check=False,
            env=env,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        return torch.load(checkpoint, map_location="cpu", weights_only=False)

    split = tmp_path / "split.pt"
    first = run(split, 2)
    assert (first["step"], first["tokens_seen"]) == (2, 60)
    resumed = run(split, 2, "--resume")
    continuous = run(tmp_path / "continuous.pt", 4)
    assert (resumed["step"], resumed["tokens_seen"]) == (4, 120)
    assert torch.equal(resumed["batch_rng_state"], continuous["batch_rng_state"])
    assert resumed["scheduler"] == continuous["scheduler"]
    for name, value in resumed["model"].items():
        torch.testing.assert_close(value, continuous["model"][name])
