"""Non-production CPU study. Real Byte inputs; no release or approval override."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from scripts import evaluate_anc_omega_byte as evaluator

SOURCE = "python/cpython@60403a5409ff2c3f3b07dd2ca91a7a3e096839c7"
TRAIN = ("Doc/tutorial/introduction.rst", "054bac59c955d5a960cfffbf5046749c63059be2")
EVAL = ("Doc/tutorial/classes.rst", "492568961d8a513d25b03b0312606e825b3ba370")
CONTEXT = 32
OFFSETS = (128, 640)
PANEL = (512, 609)
SEED = 211


def pinned(path, identity):
    raw = path.read_bytes()
    # Git blob identity is checked against the exact upstream commit tree.
    digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if digest != identity[1]:
        raise ValueError(f"source blob mismatch: {identity[0]}")
    raw.decode("utf-8")
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("eval", type=Path)
    parser.add_argument("--verify-resume", action="store_true")
    args = parser.parse_args()
    train, heldout = pinned(args.train, TRAIN), pinned(args.eval, EVAL)
    panel = heldout[slice(*PANEL)]
    assert len(panel) == PANEL[1] - PANEL[0]
    assert all(panel[i:i + CONTEXT] not in train for i in range(len(panel) - CONTEXT + 1))
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device = torch.device("cpu")
    manifest, candidate = evaluator.trainer.load_model_candidate(evaluator.MANIFEST)
    assert candidate["family"] == "anc_omega"

    def build():
        return evaluator.trainer.build_training_model(
            candidate, activation_checkpoint_chunk_size=CONTEXT,
        )

    model = build()
    count = manifest["parameter_accounting"]["formula_trainable_parameters"]
    assert model.count_parameters() == count == 99_807_776
    baseline = evaluator._score_bytes(model.eval(), panel, CONTEXT, device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    model.train()
    def update(model, opt, offset):
        model.train()
        ids = torch.tensor(list(train[offset:offset + CONTEXT + 1])).unsqueeze(0)
        assert ids.shape == (1, CONTEXT + 1)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(ids[:, :-1]).reshape(-1, 256), ids[:, 1:].reshape(-1))
        loss.backward()
        assert math.isfinite(float(loss.detach()))
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                   for p in model.parameters())
        opt.step()
        return float(loss.detach())

    # Save exactly between the two updates; never treat this schema as production.
    with TemporaryDirectory() as resume_folder:
        stage = Path(resume_folder) / "step1.pt"
        train_losses = [update(model, opt, OFFSETS[0])]
        if args.verify_resume:
            torch.save({
                "schema": "anc-byte-cpython-study-resume-v1",
                "completed_steps": 1, "next_offset": OFFSETS[1],
                "weights": model.state_dict(), "optimizer": opt.state_dict(),
                "rng": torch.get_rng_state(),
            }, stage)
        train_losses.append(update(model, opt, OFFSETS[1]))
        resume_result = None
        if args.verify_resume:
            # Keep the uninterrupted results in RAM; gradients are no longer needed.
            model.zero_grad(set_to_none=True)
            saved = torch.load(stage, map_location="cpu", weights_only=True)
            assert saved["schema"] == "anc-byte-cpython-study-resume-v1"
            assert saved["completed_steps"] == 1 and saved["next_offset"] == OFFSETS[1]
            resumed = build()
            evaluator._load_exact_state(resumed, saved["weights"])
            resumed_opt = torch.optim.AdamW(resumed.parameters(), lr=3e-4, foreach=False)
            resumed_opt.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng"])
            del saved
            resume_loss = update(resumed, resumed_opt, OFFSETS[1])
            assert resume_loss == train_losses[1]
            resumed_weights = resumed.state_dict()
            tensors = model.state_dict()
            assert tensors.keys() == resumed_weights.keys()
            assert all(torch.equal(t, resumed_weights[key]) for key, t in tensors.items())
            control_optimizer = opt.state_dict()
            actual_optimizer = resumed_opt.state_dict()
            assert control_optimizer["param_groups"] == actual_optimizer["param_groups"]
            assert control_optimizer["state"].keys() == actual_optimizer["state"].keys()
            for key, expected in control_optimizer["state"].items():
                actual = actual_optimizer["state"][key]
                assert expected.keys() == actual.keys()
                assert all(torch.equal(t, actual[k]) for k, t in expected.items())
            assert evaluator._score_bytes(resumed.eval(), panel, CONTEXT, device) == (
                evaluator._score_bytes(model.eval(), panel, CONTEXT, device)
            )
            resume_result = {
                "split": [1, 1], "optimizer_step_two_exact": True,
                "loss_step_two_exact": True, "parameter_tensors_exact": len(tensors),
            }
            del actual_optimizer, control_optimizer, resumed_weights, resumed_opt, resumed
    trained = evaluator._score_bytes(model.eval(), panel, CONTEXT, device)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "study-only-weights.pt"
        torch.save({"schema": "anc-byte-cpython-study-v1", "weights": model.state_dict()}, path)
        checkpoint_sha = evaluator.trainer.corpus_sha256(path)
        model.zero_grad(set_to_none=True)
        del opt, model
        gc.collect()
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["schema"] == "anc-byte-cpython-study-v1"
        restored = build().eval()
        evaluator._load_exact_state(restored, saved["weights"])
        after_restore = evaluator._score_bytes(restored, panel, CONTEXT, device)
        assert trained == after_restore
    print(json.dumps({
        "study_only": True, "official_release": False, "production_checkpoint": False,
        "source": SOURCE, "train_chapter": TRAIN[0], "eval_chapter": EVAL[0],
        "train_source_sha256": hashlib.sha256(train).hexdigest(),
        "eval_source_sha256": hashlib.sha256(heldout).hexdigest(),
        "panel_sha256": hashlib.sha256(panel).hexdigest(), "panel_byte_offsets": PANEL,
        "train_byte_offsets": OFFSETS, "checkpoint_sha256": checkpoint_sha,
        "manifest_sha256": evaluator.trainer.corpus_sha256(evaluator.MANIFEST),
        "parameters": count, "seed": SEED, "optimizer_steps": len(OFFSETS),
        "target_bytes": len(OFFSETS) * CONTEXT, "training_loss_nats": train_losses,
        "optimizer_resume": resume_result, "initial": baseline, "after_restore": after_restore, "checkpoint_score_parity": True,
    }, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
