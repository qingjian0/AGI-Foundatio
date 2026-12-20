"""Run an isolated, non-production ANC Byte checkpoint handoff on pinned real text."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts import study_anc_omega_cpython_byte as pilot
from scripts.checkpoint_runtime_contract import validate_resume_runtime
from scripts.corpus_provenance import read_json_document
from scripts.stage_anc_runtime_capture import checkpoint_runtime_contract

EVAL = ("Doc/tutorial/datastructures.rst", "73f17adeea72decc1f8167bcd37b842b7e9dc80b")
CONTEXT = 32
SUPPORTED_STEPS = (8, 24)
SCHEMA = "anc-byte-staging-handoff-v2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("initial", "resume", "evaluate", "control"))
    parser.add_argument("train", type=Path)
    parser.add_argument("eval", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--steps", choices=SUPPORTED_STEPS, default=8, type=int)
    args = parser.parse_args()
    split = args.steps // 2
    offsets = tuple(128 + 192 * i for i in range(args.steps))
    train = pilot.pinned(args.train, pilot.TRAIN)
    heldout = pilot.pinned(args.eval, EVAL)
    starts = [i for i in range(1024, len(heldout)-1024, 1025)
              if all(heldout[j:j+32] not in train for j in range(i, i+994))]
    if not starts:
        raise ValueError("no nonoverlapping held-out window")
    start = starts[0]
    panel = heldout[start:start+1025]
    batches = [train[i:i+CONTEXT+1] for i in offsets]
    if any(len(x) != CONTEXT+1 for x in batches):
        raise ValueError("incomplete training window")
    ev = pilot.evaluator
    sha = ev.trainer.corpus_sha256
    digest = lambda data: hashlib.sha256(data).hexdigest()
    _, manifest_fingerprint = read_json_document(ev.MANIFEST)
    torch.set_num_threads(2)
    runtime = checkpoint_runtime_contract(torch.device("cpu"))
    contract = {"train_sha256": digest(train), "eval_sha256": digest(heldout),
                "manifest_fingerprint": manifest_fingerprint, "formal_release": False, "offsets": list(offsets),
                "targets": [digest(x[1:]) for x in batches],
                "context": CONTEXT, "seed": pilot.SEED, "lr": 3e-5}
    if args.steps != 8:
        contract["steps"] = args.steps
    checkpoint = None
    if args.phase in ("resume", "evaluate"):
        if args.input is None or ev._digest(args.sha256 or "") != sha(args.input):
            raise ValueError("checkpoint digest differs")
        checkpoint = torch.load(args.input, map_location="cpu", weights_only=True)
        expected_step = split if args.phase == "resume" else args.steps
        if (checkpoint.get("schema") != SCHEMA or checkpoint.get("contract") != contract
                or checkpoint.get("step") != expected_step):
            raise ValueError("staging checkpoint contract differs")
        validate_resume_runtime(checkpoint, runtime, "float32")
        history = checkpoint.get("losses")
        if not isinstance(history, list) or len(history) != expected_step or not all(
            isinstance(x, float) and math.isfinite(x) for x in history
        ):
            raise ValueError("staging checkpoint loss cursor differs")
    torch.manual_seed(pilot.SEED)
    _, candidate = ev.trainer.load_model_candidate(ev.MANIFEST)
    model = ev.trainer.build_training_model(candidate, activation_checkpoint_chunk_size=CONTEXT)
    if model.count_parameters() != 99_807_776:
        raise ValueError("model parameter count differs")
    if checkpoint is not None:
        ev._load_exact_state(model, checkpoint["weights"])
    data = {"phase": args.phase, "study_only": True, "formal_release": False,
            "contract": contract, "eval_panel_sha256": digest(panel),
            "eval_panel_bounds": [start, start+len(panel)]}
    if args.phase == "evaluate":
        del checkpoint
        data["score"] = ev._score_bytes(model.eval(), panel, CONTEXT, torch.device("cpu"))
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
                if set(record) != {"step", "exp_avg", "exp_avg_sq"} or record["step"].item() != split:
                    raise ValueError("staging checkpoint optimizer cursor differs")
                for key in ("exp_avg", "exp_avg_sq"):
                    value = record[key]
                    if value.shape != param.shape or value.dtype != param.dtype or not torch.isfinite(value).all():
                        raise ValueError("staging checkpoint optimizer tensor differs")
            opt.load_state_dict(saved_optimizer)
            torch.set_rng_state(checkpoint["rng"])
            losses.extend(checkpoint["losses"])
            del checkpoint
        if args.phase in ("initial", "control"):
            data["initial_eval"] = ev._score_bytes(model.eval(), panel, CONTEXT, torch.device("cpu"))
        end = split if args.phase == "initial" else args.steps
        model.train()
        for batch in batches[len(losses):end]:
            ids = torch.tensor(list(batch), dtype=torch.long).unsqueeze(0)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(ids[:, :-1]).reshape(-1, 256), ids[:, 1:].reshape(-1))
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("missing or nonfinite gradient")
            opt.step()
            losses.append(float(loss.detach()))
        state = {"schema": SCHEMA, "contract": contract, "step": end, "losses": losses,
                 "weights": model.state_dict(), "optimizer": opt.state_dict(),
                 "rng": torch.get_rng_state(), "runtime_contract": runtime,
                 "cuda_rng_state": None, "scaler_state_dict": {}, "elapsed_seconds": 0.0}
        torch.save(state, args.output)
        data.update(losses=losses, step=end, output_checkpoint_sha256=sha(args.output),
                    score=ev._score_bytes(model.eval(), panel, CONTEXT, torch.device("cpu")))
    print(json.dumps(data, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
