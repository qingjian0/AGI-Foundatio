"""Compare serial ANC activation recomputation on pinned CPython text (CPU only)."""
import hashlib
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.anc_omega import ANCOmegaModel
from scripts import study_anc_omega_cpython_byte as pilot

CONTEXT = 256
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
    model = ANCOmegaModel(candidate, activation_checkpoint_chunk_size=None if profile == "off" else int(profile))
    assert model.count_parameters() == 99_807_776
    assert model.parameter_manifest()["solution"]["backend"] == "torch_serial"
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
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    score = pilot.evaluator._score_bytes(model.eval(), panel, CONTEXT, torch.device("cpu"))
    flat = dict(model.state_dict())
    for i, entry in opt.state_dict()["state"].items():
        for field, value in entry.items():
            flat[f"adamw/{i}/{field}"] = value
    error = None
    failures = {"weights": 0, "adamw": 0}
    all_torch_equal = {"weights": True, "adamw": True}
    if action == "save":
        torch.save(flat, snapshot)
    else:
        saved = torch.load(snapshot, weights_only=True, mmap=True)
        assert saved.keys() == flat.keys()
        error = {"weights": 0.0, "adamw": 0.0}
        for key, value in flat.items():
            # Bounded comparison workspace, avoiding two live models.
            assert value.shape == saved[key].shape and value.dtype == saved[key].dtype
            for actual, expected in zip(
                value.flatten().split(262144), saved[key].flatten().split(262144), strict=True,
            ):
                group = "adamw" if key.startswith("adamw/") else "weights"
                failures[group] += int((~torch.isclose(actual, expected, rtol=3e-5, atol=3e-6)).sum())
                all_torch_equal[group] = all_torch_equal[group] and torch.equal(actual, expected)
                error[group] = max(error[group], float((actual - expected).abs().max()))
    return dict(profile=profile, step_seconds=elapsed, losses=losses, score=score,
                parameter_count=model.count_parameters(), max_abs_error=error, tensor_count=len(flat), failures=failures, all_torch_equal=all_torch_equal,
                training_peak_rss_kib_linux=rss, warm_target_bytes_per_second=2*CONTEXT/sum(elapsed[1:]),
                train_sha256=hashlib.sha256(train).hexdigest(), panel_sha256=hashlib.sha256(panel).hexdigest())


def main():
    train, held, *extra = sys.argv[1:]
    if extra:
        print(json.dumps(worker(train, held, *extra), allow_nan=False))
        return
    with tempfile.TemporaryDirectory(prefix="anc-remat-") as tmp:
        snapshot = str(Path(tmp) / "reference.pt")
        rows = [json.loads(subprocess.check_output(
            [sys.executable, "-m", "scripts.study_anc_remat_realtext",
             train, held, arm, action, snapshot], text=True,
        )) for arm, action in (("off", "save"), ("64", "compare"), ("128", "compare"))]
    baseline = rows[0]
    for row in rows[1:]:
        for key in ("train_sha256", "panel_sha256", "parameter_count", "tensor_count"):
            assert row[key] == baseline[key]
        row["max_loss_delta"] = max(abs(x-y) for x,y in zip(row["losses"], baseline["losses"], strict=True))
        row["bpb_delta"] = abs(row["score"]["bits_per_byte"] - baseline["score"]["bits_per_byte"])
    print(json.dumps(dict(study_only=True, formal_release=False, device="cpu", dtype="float32", threads=2, torch_version=str(torch.__version__),
                          cpu=next(x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),
                          seed=pilot.SEED, context=CONTEXT, offsets=OFFSETS, arms=rows,
                          timed_step_indices=[1, 2],
                          timed_scope="zero_grad, forward, cross-entropy, backward, AdamW; excludes input construction, grad checks, eval, I/O",
                          rss_scope="peak process RSS through end of training, excludes subsequent evaluation and checkpoint I/O",
                          comparison_scope="post-update weights and AdamW snapshots; no resume test",
                          tensor_rtol=3e-5, tensor_atol=3e-6, loss_bpb_atol=1e-5), allow_nan=False), flush=True)
    if any(row["max_loss_delta"] > 1e-5 or row["bpb_delta"] > 1e-5
           or any(row["failures"].values()) for row in rows[1:]):
        raise SystemExit("Remat parity gate failed; diagnostics above")


if __name__ == "__main__":
    main()
