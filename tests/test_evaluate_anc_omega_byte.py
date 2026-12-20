"""Independent arithmetic and opt-in binding tests; no production data fixtures."""

import inspect
import math
from argparse import Namespace

import pytest
import torch
from torch.nn import functional as F

from scripts import evaluate_anc_omega_byte as evaluator


def fixture_checkpoint():
    candidate = {
        "family": "anc_omega", "parameter_target": 1160, "parameter_tolerance_pct": 100,
        "factors": {
            "recurrent_update": "grouped_tanh_exact", "position": "recurrent_order",
            "hidden_width": 4, "group_dim": 2, "feed_forward_width": 8, "depth": 1,
            "context": 8, "contraction_bound": 0.95,
        },
    }
    torch.manual_seed(27)
    model = evaluator.trainer.build_training_model(
        candidate, activation_checkpoint_chunk_size=1,
    ).eval()
    contract = {
        "corpus_sha256": "a" * 64, "model_manifest_sha256": "b" * 64,
        "seed": 27, "token_budget": 64, "batch_size": 1, "sequence_length": 8,
        "gradient_accumulation_steps": 1, "activation_checkpoint_chunk_size": 1,
        "learning_rate": .01, "weight_decay": .01, "gradient_clip_norm": 1.,
        "warmup_ratio": .1, "precision": "float32", "eval_batches": 1,
        "model_family": "anc_omega", "model_implementation": evaluator.trainer.ANC_ARCHITECTURE,
    }
    checkpoint = {
        "schema_version": evaluator.SCHEMA, "contract": contract, "completed_steps": 1,
        "processed_tokens": 8, "model_state_dict": model.state_dict(),
        "optimizer_state_dict": {}, "train_rng_state": None, "torch_rng_state": None,
        "parameter_count": model.count_parameters(),
    }
    return model, checkpoint


def bind(checkpoint, count):
    return evaluator._bind_contract(
        checkpoint, corpus_sha256="a" * 64, manifest_sha256="b" * 64,
        parameter_count=count, max_context=8,
    )


def test_native_round_trip_and_exact_byte_accounting(tmp_path):
    model, checkpoint = fixture_checkpoint()
    path = tmp_path / "only-a-unit-fixture.pt"
    torch.save(checkpoint, path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert bind(loaded, model.count_parameters()) == (1, "serial_reference")
    evaluator._load_exact_state(model, loaded["model_state_dict"])
    data = "a中z".encode()
    actual = evaluator._score_bytes(model, data, 3, torch.device("cpu"))
    with torch.inference_mode():
        ids = torch.tensor(list(data))
        logprobs = torch.cat([
            model(ids[:3].unsqueeze(0))[0].log_softmax(-1),
            model(ids[3:-1].unsqueeze(0))[0].log_softmax(-1),
        ])
        expected = F.nll_loss(logprobs, ids[1:]).item() / math.log(2)
    assert actual["scored_bytes"] == 4
    assert actual["windows"] == 2
    assert actual["bits_per_byte"] == pytest.approx(expected)


@pytest.mark.parametrize(("group", "field", "value"), [
    ("checkpoint", "schema_version", "agi-100m-linear-attention-checkpoint-v1"),
    ("checkpoint", "parameter_count", 99_807_776),
    ("checkpoint", "processed_tokens", 8.0),
    ("checkpoint", "completed_steps", 0),
    ("contract", "model_family", "linear_attention"),
    ("contract", "model_implementation", "foreign_runtime"),
    ("contract", "adjoint", "unknown"),
    ("contract", "corpus_sha256", "c" * 64),
    ("contract", "model_manifest_sha256", "d" * 64),
    ("contract", "sequence_length", 64),
    ("contract", "token_budget", 7),
])
def test_contract_rejects_foreign_and_corrupt_metadata(group, field, value):
    model, checkpoint = fixture_checkpoint()
    (checkpoint if group == "checkpoint" else checkpoint["contract"])[field] = value
    with pytest.raises((TypeError, ValueError)):
        bind(checkpoint, model.count_parameters())


@pytest.mark.parametrize("fault", ["shape", "dtype", "nonfinite", "missing"])
def test_tensor_validation(fault):
    model, checkpoint = fixture_checkpoint()
    state = checkpoint["model_state_dict"]
    key = next(iter(state))
    if fault == "shape":
        state[key] = state[key][:1]
    elif fault == "dtype":
        state[key] = state[key].double()
    elif fault == "nonfinite":
        state[key] = torch.full_like(state[key], float("nan"))
    else:
        del state[key]
    with pytest.raises(ValueError, match="checkpoint tensor"):
        evaluator._load_exact_state(model, state)


def test_public_run_requires_release_validation_before_loading_model(tmp_path, monkeypatch):
    path = tmp_path / "eval.txt"
    path.write_bytes(b"fixture")
    args = Namespace(
        eval_file=path, eval_sha256=evaluator.trainer.corpus_sha256(path),
        checkpoint_sha256="c" * 64, threads=1,
        corpus=tmp_path / "missing.bin", corpus_manifest=tmp_path / "missing.json",
    )
    signature = inspect.signature(evaluator.trainer.validate_release_manifest)
    assert signature.parameters["required_approvals"].default == 14
    assert signature.parameters["expected_target_bytes"].default == 2_000_000_000

    def forbidden(*args, **kwargs):
        pytest.fail("not allowed to load weights before production source approval")

    monkeypatch.setattr(evaluator.torch, "load", forbidden)
    with pytest.raises(FileNotFoundError, match="missing.json"):
        evaluator.run(args)
