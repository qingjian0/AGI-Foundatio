"""Optional serial adjoint vs default on frozen real text; CPU staging only."""
import argparse
import gc
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics
import tempfile
import time

import torch
from torch.nn import functional as F
from scripts import study_anc_omega_cpython_byte as pilot
from scripts.study_anc_byte_context128_time import DEV
from scripts.study_anc_pinned_main import load_main

MAIN = "dcdd02aee4fdf3f961008163745b4e2ed2e72e4d"
LENGTH = 128
STEPS = 8
WARMUP = 2
SEED = 211
MAX_ERROR = 5e-5


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("train", type=Path)
    p.add_argument("dev", type=Path)
    p.add_argument("--serial-first", action="store_true")
    args = p.parse_args()
    trainer, paths, blobs = load_main(args.checkout, MAIN)
    factory = trainer.build_training_model
    if "serial_backward" not in inspect.signature(factory).parameters:
        raise ValueError("pinned factory does not support the requested serial adjoint")
    _, candidate = trainer.load_model_candidate(paths["manifest"])
    torch.set_num_threads(2)
    train = pilot.pinned(args.train, pilot.TRAIN)
    dev = pilot.pinned(args.dev, DEV)[512:1537]
    if len(dev) != 1025 or any(dev[i:i+32] in train for i in range(994)):
        raise ValueError("invalid or overlapping heldout panel")
    batches = [train[128 + i * 192: 257 + i * 192] for i in range(STEPS)]
    if any(len(b) != LENGTH + 1 for b in batches):
        raise ValueError("incomplete training window")
    inputs = [torch.tensor(list(b), dtype=torch.long)[None] for b in batches]
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        for serial in (True, False) if args.serial_first else (False, True):
            torch.manual_seed(SEED)
            kwargs = {"serial_backward": True} if serial else {}
            model = factory(candidate, activation_checkpoint_chunk_size=LENGTH, **kwargs)
            blocks = [m for m in model.modules() if hasattr(m, "serial_backward")]
            assert blocks and all(m.serial_backward == serial for m in blocks)
            if model.count_parameters() != 99_807_776:
                raise ValueError("unexpected model size")
            opt = torch.optim.AdamW(model.parameters(), lr=3e-5, foreach=False)
            seconds, losses = [], []
            for ids in inputs:
                start = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(ids[:, :-1]).reshape(-1, 256), ids[:, 1:].reshape(-1))
                loss.backward()
                opt.step()
                seconds.append(time.perf_counter() - start)
                losses.append(float(loss.detach()))
            mode = "serial" if serial else "default"
            with torch.no_grad():
                heldout = pilot.evaluator._score_bytes(model.eval(), dev, LENGTH, torch.device("cpu"))
            result[mode] = {"seconds": seconds, "losses": losses,
                            "warm_median_seconds": statistics.median(seconds[WARMUP:]),
                            "heldout": heldout}
            state = model.state_dict()
            if len(result) == 1:
                torch.save(state, Path(tmp) / "first.pt")
            else:
                first = torch.load(Path(tmp) / "first.pt", weights_only=True, map_location="cpu")
                assert first.keys() == state.keys()
                errors = [float((value - first[name]).abs().max()) for name, value in state.items()]
                assert all(math.isfinite(x) for x in errors)
                max_weight = max(errors)
                del first
            del model, state, opt, loss
            gc.collect()
    max_loss = max(abs(a-b) for a,b in zip(result["serial"]["losses"], result["default"]["losses"], strict=True))
    bpb_gap = abs(result["serial"]["heldout"]["bits_per_byte"] - result["default"]["heldout"]["bits_per_byte"])
    assert max(max_loss, max_weight, bpb_gap) <= MAX_ERROR, (max_loss, max_weight, bpb_gap)
    print(json.dumps({"pinned_main": MAIN, "blobs": blobs, "seed": SEED, "input_length": LENGTH, "steps": STEPS,
                      "target_bytes": STEPS*LENGTH, "target_sha256": hashlib.sha256(b"".join(b[1:] for b in batches)).hexdigest(),
                      "warmup_excluded": WARMUP, "serial_first": args.serial_first, "results": result,
                      "max_weight_diff": max_weight, "max_loss_diff": max_loss, "heldout_diff": bpb_gap,
                      "tolerance": MAX_ERROR, "formal_release": False}, allow_nan=False))

if __name__ == "__main__":
    main()
