"""Context-128 measured update-time crossing on shared from-scratch Byte training stream, not production training."""

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.transformer_family import TransformerFamilyModel
from scripts import study_anc_omega_cpython_byte as pilot

SEEDS = (211, 307, 401)
STEPS = (128, 640, 1152, 1664) + tuple(2176 + 192*i for i in range(12)) + tuple(4480 + 192*i for i in range(32))
RATES = {"anc_omega": 3e-5, "transformer": 1e-4}
UPDATE_BUDGET_SECONDS = 24.0
STEPS += tuple(11008 + 144*i for i in range(16))
CHAPTER_EXTENSION = [("train", "modules", "errors")[i % 3] for i in range(16)]
TRAIN_EXPANSION = {
    "modules": ("Doc/tutorial/modules.rst", "0316239e776a95b08d39adbcc89741f43d44b098"),
    "errors": ("Doc/tutorial/errors.rst", "24fa01428fd0c081581fe4e0164229edc1446deb"),
}
CHAPTER_PLAN = ["train"] * 16 + [
    ("train", "modules", "errors")[i % 3] for i in range(32)
]

DEV = ("Doc/tutorial/controlflow.rst", "fd765e58ff2485ec0b2c2d79372a2f92984d05ab")
HOLDOUT = ("doc/src/manual/variables.md", "cffc1f9bc82ef13259409bf9f086b09212088e52")
HOLDOUT_SOURCE = "JuliaLang/julia@c769e659c441ccb3f26352557cf13cfb81409b5e"
JULIA_ARRAYS = ("doc/src/manual/arrays.md", "6bfc3bf693bc609853b458576ad03949e15e34ff")
RUST_ENUMS = ("src/ch06-01-defining-an-enum.md", "74e460d1e464693be3c7b9246b38d66489aa0aae")
RUST_SOURCE = "rust-lang/book@c976903459e37407cfa6964530ea3469957b3549"
SPAN = (512, 769)
EXTERNAL_SPAN = (2304, 3329)
SPANS = {"dev": SPAN, "holdout": SPAN, "julia_arrays": (3328, 4353),
         "rust_enums": EXTERNAL_SPAN}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("train", "dev", "holdout", "julia_arrays", "rust_enums", "modules", "errors"):
        p.add_argument(label, type=Path)
    p.add_argument("--seed", required=True, choices=SEEDS, type=int)
    args = p.parse_args()
    train = pilot.pinned(args.train, pilot.TRAIN)
    training = {"train": train} | {
        name: pilot.pinned(getattr(args, name), identity)
        for name, identity in TRAIN_EXPANSION.items()
    }
    panels = {
        name: pilot.pinned(getattr(args, name), identity)[slice(*SPANS[name])]
        for name, identity in (("dev", DEV), ("holdout", HOLDOUT),
                               ("julia_arrays", JULIA_ARRAYS),
                               ("rust_enums", RUST_ENUMS))
    }
    context = 128
    overlap_guard = 32
    for name, data in panels.items():
        assert len(data) == SPANS[name][1] - SPANS[name][0]
        assert all(
            data[i:i+overlap_guard] not in document
            for document in training.values() for i in range(len(data)-overlap_guard+1)
        ), f"{name}: shared exact {overlap_guard}-byte substring with training"
    manifest, candidate = pilot.evaluator.trainer.load_model_candidate(pilot.evaluator.MANIFEST)
    assert candidate["family"] == "anc_omega"
    torch.set_num_threads(2)
    device = torch.device("cpu")

    def score(model):
        model.eval()
        return {str(window): {
            k: pilot.evaluator._score_bytes(model, v, window, device)["bits_per_byte"]
            for k, v in panels.items()
        } for window in (32, 128)}

    results = []
    pairs = list(RATES.items())
    full_plan = CHAPTER_PLAN + CHAPTER_EXTENSION
    for arm, lr in pairs:
        assert len(full_plan) == len(STEPS)
        torch.manual_seed(args.seed)
        if arm == "anc_omega":
            model = pilot.evaluator.trainer.build_training_model(
                candidate, activation_checkpoint_chunk_size=context,
            )
            expected = manifest["parameter_accounting"]["formula_trainable_parameters"]
            assert expected == 99_807_776
        else:
            path = pilot.evaluator.trainer.ROOT / (
                "experiments/architecture-search/agi-100m-matched-family-reference-v1.json"
            )
            catalog = json.loads(path.read_text(encoding="utf-8"))
            spec = next(c for c in catalog["candidates"] if c["candidate_id"] == "A100-TRF-001")
            model = TransformerFamilyModel(spec)
            expected = spec["expected"]["trainable_parameters"]
            assert expected == 100_024_704
        assert model.count_parameters() == expected
        opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
        initial = score(model)
        trajectory = []
        update_seconds = 0.0
        crossing = None
        for step, (start, chapter) in enumerate(zip(STEPS, full_plan, strict=True), 1):
            source = training[chapter]
            model.train()
            ids = torch.tensor(list(source[start:start + context + 1])).unsqueeze(0)
            assert ids.shape == (1, context + 1)
            opt.zero_grad(set_to_none=True)
            started = time.perf_counter()
            loss = F.cross_entropy(model(ids[:, :-1]).reshape(-1, 256), ids[:, 1:].reshape(-1))
            loss.backward()
            loss_value = float(loss.detach())
            norm = float(torch.nn.utils.get_total_norm(
                [p.grad for p in model.parameters()], error_if_nonfinite=True,
            ))
            assert math.isfinite(loss_value) and math.isfinite(norm)
            opt.step()
            elapsed = time.perf_counter() - started
            update_seconds += elapsed
            reached = crossing is None and update_seconds >= UPDATE_BUDGET_SECONDS
            trajectory.append({
                "step": step, "chapter": chapter, "training_nats": loss_value,
                "training_gradient_l2_unclipped": norm, "forward_to_update_seconds": elapsed,
                "cumulative_update_seconds": update_seconds, "bpb": score(model) if (reached or step == 16) else None,
            })
            if reached:
                crossing = trajectory[-1]
            if step >= 16 and crossing is not None:
                break
        assert crossing is not None, f"{arm}: cap not crossed in {len(trajectory)} updates"
        results.append({
            "arm": arm, "parameters": expected, "lr": lr, "initial_bpb": initial,
            "trajectory": trajectory, "time_crossing": crossing,
            "crossing_target_bytes": crossing["step"] * context,
        })
        del opt, model
        gc.collect()
    print(json.dumps({
        "study_only": True, "seed": args.seed, "context": context,
        "source": pilot.SOURCE, "holdout_source": HOLDOUT_SOURCE, "rust_source": RUST_SOURCE, "train_offsets": STEPS,
        "update_budget_seconds": UPDATE_BUDGET_SECONDS,
        "timing_scope": "CPU forward/backward/grad norm/AdamW only; no scoring or startup",
        "max_target_bytes_per_arm": context * len(STEPS), "panel_offsets": SPANS,
        "train_chapter_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in training.items()},
        "train_expansion": TRAIN_EXPANSION,
        "panel_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in panels.items()},
        "scored_bytes_per_panel": {k: len(v) - 1 for k, v in panels.items()}, "arms": results,
        "chapters": {"train": pilot.TRAIN[0], "dev": DEV[0], "holdout": HOLDOUT[0],
                     "julia_arrays": JULIA_ARRAYS[0], "rust_enums": RUST_ENUMS[0]},
    }, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
