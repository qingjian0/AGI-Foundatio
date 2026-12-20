"""Fixed two-rate full ANC Byte research study, not production training."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts import study_anc_omega_cpython_byte as pilot

SEEDS = (211, 307, 401)
STEPS = (128, 640, 1152, 1664) + tuple(2176 + 192*i for i in range(12)) + tuple(4480 + 192*i for i in range(32))
RATES = (3e-4, 3e-5)
DEV = ("Doc/tutorial/controlflow.rst", "fd765e58ff2485ec0b2c2d79372a2f92984d05ab")
HOLDOUT = ("doc/src/manual/variables.md", "cffc1f9bc82ef13259409bf9f086b09212088e52")
HOLDOUT_SOURCE = "JuliaLang/julia@c769e659c441ccb3f26352557cf13cfb81409b5e"
JULIA_FUNCTIONS = ("doc/src/manual/functions.md", "0eaf6ebd8ac4d37a70580cce99d58e2eb3850a99")
RUST_OWNERSHIP = ("src/ch04-01-what-is-ownership.md", "aa8fc61b00c415da53ce62396ee2ff49c4cb2bb6")
RUST_SOURCE = "rust-lang/book@c976903459e37407cfa6964530ea3469957b3549"
SPAN = (512, 769)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("train", "dev", "holdout", "julia_functions", "rust_ownership"):
        p.add_argument(label, type=Path)
    p.add_argument("--seed", required=True, choices=SEEDS, type=int)
    args = p.parse_args()
    train = pilot.pinned(args.train, pilot.TRAIN)
    panels = {
        name: pilot.pinned(getattr(args, name), identity)[slice(*SPAN)]
        for name, identity in (("dev", DEV), ("holdout", HOLDOUT),
                               ("julia_functions", JULIA_FUNCTIONS),
                               ("rust_ownership", RUST_OWNERSHIP))
    }
    context = pilot.CONTEXT
    for data in panels.values():
        assert len(data) == SPAN[1] - SPAN[0]
        assert all(data[i:i+context] not in train for i in range(len(data)-context+1))
    manifest, candidate = pilot.evaluator.trainer.load_model_candidate(pilot.evaluator.MANIFEST)
    assert candidate["family"] == "anc_omega"
    torch.set_num_threads(2)
    device = torch.device("cpu")

    def score(model):
        model.eval()
        return {k: pilot.evaluator._score_bytes(model, v, context, device)["bits_per_byte"]
                for k, v in panels.items()}

    results = []
    for lr in RATES:
        torch.manual_seed(args.seed)
        model = pilot.evaluator.trainer.build_training_model(
            candidate, activation_checkpoint_chunk_size=context,
        )
        assert model.count_parameters() == manifest["parameter_accounting"][
            "formula_trainable_parameters"] == 99_807_776
        opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
        initial = score(model)
        if results:
            assert initial == results[0]["initial_bpb"]
        trajectory = []
        for start in STEPS:
            model.train()
            ids = torch.tensor(list(train[start:start + context + 1])).unsqueeze(0)
            assert ids.shape == (1, context + 1)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(ids[:, :-1]).reshape(-1, 256), ids[:, 1:].reshape(-1))
            loss.backward()
            loss_value = float(loss.detach())
            norm = float(torch.nn.utils.get_total_norm(
                [p.grad for p in model.parameters()], error_if_nonfinite=True,
            ))
            assert math.isfinite(loss_value) and math.isfinite(norm)
            opt.step()
            step = 1 + STEPS.index(start)
            trajectory.append({
                "step": step, "training_nats": loss_value,
                "training_gradient_l2_unclipped": norm, "bpb": score(model) if step in (1, 4, 8, 12, 16, 24, 32, 48) else None,
            })
        results.append({"lr": lr, "initial_bpb": initial, "trajectory": trajectory})
        del opt, model
        gc.collect()
    print(json.dumps({
        "study_only": True, "seed": args.seed, "context": context,
        "parameters": 99_807_776, "source": pilot.SOURCE, "holdout_source": HOLDOUT_SOURCE, "rust_source": RUST_SOURCE, "train_offsets": STEPS,
        "target_bytes_per_arm": context * len(STEPS), "panel_offset": SPAN,
        "panel_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in panels.items()},
        "scored_bytes_per_panel": SPAN[1] - SPAN[0] - 1, "arms": results,
        "chapters": {"train": pilot.TRAIN[0], "dev": DEV[0], "holdout": HOLDOUT[0],
                     "julia_functions": JULIA_FUNCTIONS[0], "rust_ownership": RUST_OWNERSHIP[0]},
    }, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
