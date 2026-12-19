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


def test_strict_flat_resume_locks_tokenizer_and_streams(tmp_path, monkeypatch):
    import hashlib
    import json
    import struct

    from scripts import pretrain_lm100m as trainer

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"fixture tokenizer A")
    profile = tmp_path / "profile.json"
    profile.write_text('{"codec":"test-v1"}', encoding="utf-8")

    def write_tokens(directory, role, offset=0, tokenizer_bytes=b"fixture tokenizer A"):
        path = directory / f"{role}.bin"
        vals = list(range(64))
        if offset:
            vals[4], vals[5] = vals[5], vals[4]
        raw = struct.pack("<64i", *vals)
        path.write_bytes(raw)
        manifest = directory / f"{role}.json"
        meta = {
            "storage_format": "raw-int32-le", "dtype": "int32", "byte_order": "little",
            "token_file_bytes": 256, "tokens": 64, "token_id_min": 0, "token_id_max": 63,
            "output_sha256": digest(raw), "tokenizer_sha256": digest(tokenizer_bytes),
            "split": role,
        }
        manifest.write_text(json.dumps(meta), encoding="utf-8")
        return path, manifest

    checkpoint = tmp_path / "checkpoint.pt"

    def run(train, val, *, resume, strict=True):
        args = [
            "pretrain_lm100m.py", "--tokens", str(train[0]), "--token-manifest", str(train[1]),
            "--validation-tokens", str(val[0]), "--validation-token-manifest", str(val[1]),
            "--checkpoint", str(checkpoint), "--small-model", "--device", "cpu",
            "--sequence-length", "8", "--batch-size", "1", "--steps", "2", "--total-steps", "4",
        ]
        if strict:
            args += ["--flat-resume-profile", str(profile), "--flat-resume-tokenizer", str(tokenizer)]
        if resume:
            args += ["--resume"]
        monkeypatch.setattr(sys, "argv", args)
        trainer.main()

    train = write_tokens(tmp_path, "train")
    val = write_tokens(tmp_path, "validation")
    run(train, val, resume=False)
    first_bytes = checkpoint.read_bytes()
    first = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert first["step"] == 2 and first["flat_resume_contract"]["version"] == 1

    def must_not_restore(*args, **kwargs):
        pytest.fail("checkpoint weights restored before strict contract validation")

    with monkeypatch.context() as guarded:
        guarded.setattr(trainer.AGI100MLM, "load_state_dict", must_not_restore)
        with pytest.raises(ValueError, match="flat resume contract mismatch"):
            run(train, val, resume=True, strict=False)
        changed = write_tokens(tmp_path, "train", offset=1)
        with pytest.raises(ValueError, match="flat resume contract mismatch"):
            run(changed, val, resume=True)
        train = write_tokens(tmp_path, "train")
        changed_val = write_tokens(tmp_path, "validation", offset=1)
        with pytest.raises(ValueError, match="flat resume contract mismatch"):
            run(train, changed_val, resume=True)
        val = write_tokens(tmp_path, "validation")
        tokenizer.write_bytes(b"fixture tokenizer B")
        swap_train = write_tokens(tmp_path, "train", tokenizer_bytes=b"fixture tokenizer B")
        swap_val = write_tokens(tmp_path, "validation", tokenizer_bytes=b"fixture tokenizer B")
        with pytest.raises(ValueError, match="flat resume contract mismatch"):
            run(swap_train, swap_val, resume=True)
        tokenizer.write_bytes(b"fixture tokenizer A")

    assert checkpoint.read_bytes() == first_bytes
    relocated = tmp_path / "moved"
    relocated.mkdir()
    run(write_tokens(relocated, "train"), write_tokens(relocated, "validation"), resume=True)
    final = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert final["step"] == 4 and final["tokens_seen"] == 28
    assert final["flat_resume_contract"] == first["flat_resume_contract"]
