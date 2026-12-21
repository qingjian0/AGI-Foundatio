"""Exploratory CPU A/B on pinned CPython text; no production weights or GPU."""
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.anc_omega import ANCOmegaModel
from scripts import study_anc_omega_cpython_byte as pilot

CONTEXT = 64
OFFSETS = (128, 640, 1152)


def worker(train_path, eval_path, profile, action, snapshot):
    train = pilot.pinned(Path(train_path), pilot.TRAIN)
    held = pilot.pinned(Path(eval_path), pilot.EVAL)
    panel = held[slice(*pilot.PANEL)]
    assert len(panel) == pilot.PANEL[1] - pilot.PANEL[0]
    assert all(panel[i:i + 32] not in train for i in range(len(panel) - 31))
    torch.set_num_threads(2)
    torch.manual_seed(pilot.SEED)
    _, candidate = pilot.evaluator.trainer.load_model_candidate(pilot.evaluator.MANIFEST)
    model = ANCOmegaModel(candidate, activation_checkpoint_chunk_size=CONTEXT,
                          parallel_memory_scan=(profile == "affine"))
    assert model.count_parameters() == 99_807_776
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, foreach=False)
    elapsed, losses = [], []
    for offset in OFFSETS:
        ids = torch.tensor(list(train[offset:offset + CONTEXT + 1])).unsqueeze(0)
        assert ids.shape == (1, CONTEXT + 1)
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(ids[:, :-1]).reshape(-1, 256), ids[:, 1:].flatten())
        loss.backward()
        opt.step()
        elapsed.append(time.perf_counter() - start)
        losses.append(float(loss.detach()))
        assert math.isfinite(losses[-1])
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())
    score = pilot.evaluator._score_bytes(model.eval(), panel, CONTEXT, torch.device("cpu"))
    flat = dict(model.state_dict())
    for i, entry in opt.state_dict()["state"].items():
        for field, value in entry.items():
            flat[f"adamw/{i}/{field}"] = value
    error = None
    failures = []
    if action == "save":
        torch.save(flat, snapshot)
    else:
        saved = torch.load(snapshot, weights_only=True, mmap=True)
        assert saved.keys() == flat.keys()
        error = {"weights": 0.0, "adamw": 0.0}
        for key, value in flat.items():
            # Bounded comparison workspace, avoiding two live models.
            assert value.shape == saved[key].shape and value.dtype == saved[key].dtype
            for chunk, (actual, expected) in enumerate(zip(
                value.flatten().split(262144), saved[key].flatten().split(262144), strict=True,
            )):
                wrong = ~torch.isclose(actual, expected, rtol=3e-5, atol=3e-6)
                if wrong.any():
                    failures.append(dict(tensor=key, chunk=chunk, elements=int(wrong.sum()),
                                         max_violation=float((actual[wrong] - expected[wrong]).abs().max())))
                group = "adamw" if key.startswith("adamw/") else "weights"
                error[group] = max(error[group], float((actual - expected).abs().max()))
    return dict(profile=profile, step_seconds=elapsed, losses=losses, score=score,
                parameter_count=model.count_parameters(), max_abs_error=error, tensor_count=len(flat), failures=failures,
                train_sha256=hashlib.sha256(train).hexdigest(), panel_sha256=hashlib.sha256(panel).hexdigest())


def main():
    train, held, *extra = sys.argv[1:]
    if extra:
        print(json.dumps(worker(train, held, *extra), allow_nan=False))
        return
    pairs = []
    for arm0, arm1 in (("serial", "affine"), ("affine", "serial")):
        with tempfile.TemporaryDirectory(prefix="anc-affine-") as tmp:
            snapshot = str(Path(tmp) / "reference.pt")
            rows = [json.loads(subprocess.check_output(
                [sys.executable, "-m", "scripts.study_anc_affine_realtext",
                 train, held, arm, action, snapshot], text=True,
            )) for arm, action in ((arm0, "save"), (arm1, "compare"))]
        a, b = rows
        for key in ("train_sha256", "panel_sha256", "parameter_count", "tensor_count"):
            assert a[key] == b[key]
        b["max_loss_delta"] = max(abs(x-y) for x,y in zip(a["losses"], b["losses"], strict=True))
        b["bpb_delta"] = abs(a["score"]["bits_per_byte"] - b["score"]["bits_per_byte"])
        pairs.append(rows)
    print(json.dumps(dict(study_only=True, formal_release=False, hardware="CPU", threads=2,
                          scope="zero_grad, forward, cross-entropy, backward, AdamW; excludes data, gradient checks, I/O and evaluation",
                          context=CONTEXT, seed=pilot.SEED, offsets=OFFSETS,
                          cold_step_index=0, warm_step_indices=[1, 2], pairs=pairs), allow_nan=False), flush=True)
    if any(pair[1]["max_loss_delta"] > 1e-5 or pair[1]["bpb_delta"] > 1e-5 for pair in pairs):
        raise SystemExit("Original loss or held-out score gate failed; diagnostics above")
    if any(row["failures"] for pair in pairs for row in pair):
        raise SystemExit("Original tensor parity gate failed; diagnostics above")


if __name__ == "__main__":
    main()
