"""Executable family adapter smoke, causality, gradient and audit tests."""

import pytest
import torch

from agi_ai.architecture_models import FAMILIES, build_architecture_model
from agi_ai.architecture_search import audit_torch_model, estimate_trainable_parameters


def _config(family: str) -> dict:
    config = {
        "family": family,
        "vocab_size": 32,
        "max_seq_len": 16,
        "hidden_size": 16,
        "n_layers": 2,
        "n_heads": 4,
        "ffn_hidden_size": 24,
        "inner_size": 24,
        "state_size": 8,
        "dt_rank": 4,
        "conv_kernel": 3,
        "feature_dim": 8,
        "kv_heads": 2,
        "window_size": 4,
        "recurrent_size": 20,
        "cell_type": "gru",
        "attention_fraction": 0.5,
        "memory_slots": 8,
        "channel_size": 20,
        "time_mix_rank": 4,
    }
    return config


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_runs_forward_loss_backward_and_parameter_audit(family: str) -> None:
    torch.manual_seed(23)
    model = build_architecture_model(_config(family))
    tokens = torch.randint(0, 32, (2, 8))
    result = model(tokens, labels=tokens)
    assert result["logits"].shape == (2, 8, 32)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
    report = audit_torch_model(model, candidate_id=family)
    assert report["trainable_parameters"] == model.trainable_parameter_count()
    assert report["trainable_parameters"] == estimate_trainable_parameters(_config(family))
    assert report["trainable_parameters"] > 0


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_is_causal(family: str) -> None:
    torch.manual_seed(31)
    model = build_architecture_model(_config(family)).eval()
    first = torch.tensor([[1, 2, 3, 4, 5, 6]])
    changed_future = torch.tensor([[1, 2, 9, 8, 7, 6]])
    with torch.inference_mode():
        logits_a = model(first)["logits"]
        logits_b = model(changed_future)["logits"]
    torch.testing.assert_close(logits_a[:, :2], logits_b[:, :2], atol=1e-5, rtol=1e-5)


def test_invalid_family_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        build_architecture_model({"family": "unknown", "hidden_size": 16, "n_layers": 1})
