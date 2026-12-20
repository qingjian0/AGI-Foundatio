"""Run an isolated, non-production ANC Byte checkpoint handoff on pinned real text."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts import study_anc_omega_cpython_byte as pilot

EVAL = ("Doc/tutorial/datastructures.rst", "73f17adeea72decc1f8167bcd37b842b7e9dc80b")
CONTEXT = 32
OFFSETS = tuple(128 + 192 * i for i in range(8))
SCHEMA = "anc-byte-staging-handoff-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("initial", "resume", "evaluate", "control"))
    parser.add_argument("train", type=Path)
    parser.add_argument("eval", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    train = pilot.pinned(args.train, pilot.TRAIN)
    heldout = pilot.pinned(args.eval, EVAL)
    starts = [i for i in range(1024, len(heldout)-1024, 1025)
              if all(heldout[j:j+32] not in train for j in range(i, i+994))]
    if not starts:
        raise ValueError("no nonoverlapping held-out window")
    start = starts[0]
    panel = heldout[start:start+1025]
    batches = [train[i:i+CONTEXT+1] for i in OFFSETS]
    if any(len(x) != CONTEXT+1 for x in batches):
        raise ValueError("incomplete training window")
    ev = pilot.evaluator
    sha = ev.trainer.corpus_sha256
    digest = lambda data: hashlib.sha256(data).hexdigest()
    contract = {"train_sha256": digest(train), "eval_sha256": digest(heldout),
                "manifest_sha256": sha(ev.MANIFEST), "offsets": list(OFFSETS),
                "targets": [digest(x[1:]) for x in batches],
                "context": CONTEXT, "seed": pilot.SEED, "lr": 3e-5}
    checkpoint = None
    if args.phase in ("resume", "evaluate"):
        if args.input is None or ev._digest(args.sha256 or "") != sha(args.input):
            raise ValueError("checkpoint digest differs")
        checkpoint = torch.load(args.input, map_location="cpu", weights_only=True)
        expected_step = 4 if args.phase == "resume" else 8
        if (checkpoint.get("schema") != SCHEMA or checkpoint.get("contract") != contract
                or checkpoint.get("step") != expected_step):
            raise ValueError("staging checkpoint contract differs")
    torch.set_num_threads(2)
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
            opt.load_state_dict(checkpoint["optimizer"])
            torch.set_rng_state(checkpoint["rng"])
            losses.extend(checkpoint["losses"])
            del checkpoint
        if args.phase in ("initial", "control"):
            data["initial_eval"] = ev._score_bytes(model.eval(), panel, CONTEXT, torch.device("cpu"))
        end = 4 if args.phase == "initial" else 8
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
                 "rng": torch.get_rng_state()}
        torch.save(state, args.output)
        data.update(losses=losses, step=end, output_checkpoint_sha256=sha(args.output),
                    score=ev._score_bytes(model.eval(), panel, CONTEXT, torch.device("cpu")))
    print(json.dumps(data, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
