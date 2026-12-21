"""Run an isolated, non-production ANC Byte checkpoint handoff on pinned real text."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts import study_anc_omega_cpython_byte as pilot
from scripts.checkpoint_runtime_contract import validate_resume_runtime
from scripts.corpus_provenance import read_json_document
from scripts.stage_anc_runtime_capture import checkpoint_runtime_contract

EVAL = ("Doc/tutorial/datastructures.rst", "73f17adeea72decc1f8167bcd37b842b7e9dc80b")
CONTEXT = 32
SUPPORTED_STEPS = (8, 24, 128, 160)
SCHEMA = "anc-byte-staging-handoff-v2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("initial", "resume", "extend", "evaluate", "control"))
    parser.add_argument("train", type=Path)
    parser.add_argument("eval", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--steps", choices=SUPPORTED_STEPS, default=8, type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.phase == "extend" and args.steps != 160:
        parser.error("extend supports the completed 128-step profile to 160 steps")
    if args.input is not None and args.phase != "evaluate" and args.input.resolve() == args.output.resolve():
        parser.error("checkpoint input and output must differ")
    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; no CPU fallback")
    if cuda and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        parser.error("CUDA replay requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8")
    device = torch.device("cuda:0" if cuda else "cpu")
    if cuda:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    split = args.steps // 2
    context = 64 if args.steps >= 128 else CONTEXT
    stride = context + 1 if args.steps >= 128 else 192
    offsets = tuple(128 + stride * i for i in range(args.steps))
    train = pilot.pinned(args.train, pilot.TRAIN)
    heldout = pilot.pinned(args.eval, EVAL)
    starts = [i for i in range(1024, len(heldout)-1024, 1025)
              if all(heldout[j:j+32] not in train for j in range(i, i+994))]
    if not starts:
        raise ValueError("no nonoverlapping held-out window")
    start = starts[0]
    panel = heldout[start:start+1025]
    batches = [train[i:i+context+1] for i in offsets]
    if any(len(x) != context+1 for x in batches):
        raise ValueError("incomplete training window")
    ev = pilot.evaluator
    sha = ev.trainer.corpus_sha256
    digest = lambda data: hashlib.sha256(data).hexdigest()
    _, manifest_fingerprint = read_json_document(ev.MANIFEST)
    torch.set_num_threads(2)
    runtime = checkpoint_runtime_contract(device)
    contract = {"train_sha256": digest(train), "eval_sha256": digest(heldout),
                "manifest_fingerprint": manifest_fingerprint, "formal_release": False, "offsets": list(offsets),
                "targets": [digest(x[1:]) for x in batches],
                "context": context, "seed": pilot.SEED, "lr": 3e-5}
    if args.steps != 8:
        contract["steps"] = args.steps
    checkpoint = None
    if args.phase in ("resume", "extend", "evaluate"):
        if args.input is None or ev._digest(args.sha256 or "") != sha(args.input):
            raise ValueError("checkpoint digest differs")
        checkpoint = torch.load(args.input, map_location="cpu", weights_only=True)
        expected_step = split if args.phase == "resume" else args.steps
        expected_contract = contract
        if args.phase == "extend":
            expected_step = 128
            expected_contract = {**contract, "steps": expected_step,
                                 "offsets": contract["offsets"][:expected_step],
                                 "targets": contract["targets"][:expected_step]}
        if (checkpoint.get("schema") != SCHEMA or checkpoint.get("contract") != expected_contract
                or checkpoint.get("step") != expected_step):
            raise ValueError("staging checkpoint contract differs")
        validate_resume_runtime(checkpoint, runtime, "float32")
        history = checkpoint.get("losses")
        if not isinstance(history, list) or len(history) != expected_step or not all(
            isinstance(x, float) and math.isfinite(x) for x in history
        ):
            raise ValueError("staging checkpoint loss cursor differs")
    torch.manual_seed(pilot.SEED)
    if cuda:
        torch.cuda.manual_seed_all(pilot.SEED)
    _, candidate = ev.trainer.load_model_candidate(ev.MANIFEST)
    model = ev.trainer.build_training_model(candidate, activation_checkpoint_chunk_size=context).to(device)
    if model.count_parameters() != 99_807_776:
        raise ValueError("model parameter count differs")
    if checkpoint is not None:
        ev._load_exact_state(model, checkpoint["weights"])
    data = {"phase": args.phase, "study_only": True, "formal_release": False,
            "contract": contract, "eval_panel_sha256": digest(panel),
            "eval_panel_bounds": [start, start+len(panel)], "runtime": runtime}
    if cuda:
        data["cuda_device"] = torch.cuda.get_device_name(device)
    if args.phase == "evaluate":
        del checkpoint
        data["score"] = ev._score_bytes(model.eval(), panel, context, device)
        data["input_checkpoint_sha256"] = args.sha256
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=contract["lr"], foreach=False)
        losses = []
        if checkpoint is not None:
            saved_optimizer = checkpoint["optimizer"]
            if saved_optimizer.get("param_groups") != opt.state_dict()["param_groups"]:
                raise ValueError("staging checkpoint optimizer settings differ")
            live_parameters = list(model.parameters())
            if set(saved_optimizer["state"]) != set(range(len(live_parameters))):
                raise ValueError("staging checkpoint optimizer parameter coverage differs")
            for i, param in enumerate(live_parameters):
                record = saved_optimizer["state"][i]
                if set(record) != {"step", "exp_avg", "exp_avg_sq"} or record["step"].item() != expected_step:
                    raise ValueError("staging checkpoint optimizer cursor differs")
                for key in ("exp_avg", "exp_avg_sq"):
                    value = record[key]
                    if value.shape != param.shape or value.dtype != param.dtype or not torch.isfinite(value).all():
                        raise ValueError("staging checkpoint optimizer tensor differs")
            opt.load_state_dict(saved_optimizer)
            torch.set_rng_state(checkpoint["rng"])
            if cuda:
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
            losses.extend(checkpoint["losses"])
            del checkpoint
        if args.phase in ("initial", "control"):
            data["initial_eval"] = ev._score_bytes(model.eval(), panel, context, device)
        end = split if args.phase == "initial" else args.steps
        model.train()
        update_count = end - len(losses)
        seconds = 0.0
        if cuda:
            torch.cuda.synchronize(device)
            baseline_allocated = torch.cuda.memory_allocated(device)
            baseline_reserved = torch.cuda.memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
        for batch in batches[len(losses):end]:
            ids = torch.tensor(list(batch), dtype=torch.long, device=device).unsqueeze(0)
            if cuda:
                torch.cuda.synchronize(device)
                started = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            state_parts = ()
            if cuda:
                initial = model.initial_state(ids.shape[0])
                state_parts = tuple(
                    tuple(t.detach().requires_grad_(True) for t in getattr(initial, name))
                    for name in ("layers", "fast_memory", "slow_memory")
                )
                logits = model(ids[:, :-1], state=type(initial)(*state_parts))
            else:
                logits = model(ids[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, 256), ids[:, 1:].reshape(-1))
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("missing or nonfinite gradient")
            if cuda and any(t.grad is None or not torch.isfinite(t.grad).all() for part in state_parts for t in part):
                raise ValueError("missing or nonfinite initial-state gradient")
            opt.step()
            if cuda:
                torch.cuda.synchronize(device)
                seconds += time.perf_counter() - started
            losses.append(float(loss.detach()))
        if cuda:
            data["cuda_training"] = {
                "scope": "updates including gradient validation; excludes setup, transfers and evaluation",
                "updates": update_count, "target_bytes": update_count * context,
                "seconds": seconds, "target_bytes_per_second": update_count * context / seconds,
                "baseline_allocated_bytes": baseline_allocated, "baseline_reserved_bytes": baseline_reserved,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "finite_parameter_gradients": sum(p.requires_grad for p in model.parameters()),
                "finite_initial_state_gradients": sum(len(part) for part in state_parts),
            }
        state = {"schema": SCHEMA, "contract": contract, "step": end, "losses": losses,
                 "weights": model.state_dict(), "optimizer": opt.state_dict(),
                 "rng": torch.get_rng_state(), "runtime_contract": runtime,
                 "cuda_rng_state": torch.cuda.get_rng_state_all() if cuda else None, "scaler_state_dict": {}, "elapsed_seconds": 0.0}
        ev.trainer._atomic_torch_save(args.output, state)
        data.update(losses=losses, step=end, output_checkpoint_sha256=sha(args.output),
                    score=ev._score_bytes(model.eval(), panel, context, device))
    print(json.dumps(data, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
