from __future__ import annotations

import math

import torch

from agi_ai.benchmark import causal_identifiability
from agi_ai.foundation import FoundationModel
from agi_ai.uagi_022_representation_diagnostics import diagnose_prompt_conditioning


def test_uagi022_measures_state_and_output_separation() -> None:
    torch.manual_seed(7)
    model = FoundationModel()
    examples = causal_identifiability(17, 9, "train")
    result = diagnose_prompt_conditioning(
        model, examples[:3], torch.device("cpu"), max_perturbation_examples=2
    )
    assert result["examples"] == 3
    assert result["hidden_size"] == 360
    assert result["pairwise_final_state_rms_distance"] >= 0.0
    assert result["pairwise_final_state_cosine_distance"] >= 0.0
    assert result["pairwise_next_byte_js_nats"] >= 0.0
    assert result["perturbation_count"] == 6
    assert result["mean_perturbation_state_rms_delta"] >= 0.0
    assert result["mean_perturbation_next_byte_js_nats"] >= 0.0
    numeric = [
        result["mean_final_state_norm"],
        result["mean_next_byte_entropy_nats"],
        result["pairwise_final_state_rms_distance"],
        result["pairwise_next_byte_js_nats"],
    ]
    assert all(math.isfinite(value) for value in numeric)


def test_uagi022_js_divergence_is_non_negative_under_roundoff() -> None:
    from agi_ai.uagi_022_representation_diagnostics import _js_divergence

    probabilities = torch.tensor([0.2, 0.3, 0.5])
    value = _js_divergence(probabilities, probabilities)
    assert value >= 0.0


def test_uagi022_preserves_model_training_mode() -> None:
    model = FoundationModel()
    model.train()
    examples = causal_identifiability(29, 9, "train")
    diagnose_prompt_conditioning(model, examples[:2], torch.device("cpu"))
    assert model.training is True


def test_uagi022_rejects_empty_examples_and_bad_perturbation_count() -> None:
    model = FoundationModel()
    try:
        diagnose_prompt_conditioning(model, [], torch.device("cpu"))
    except ValueError as exc:
        assert "non-empty" in str(exc)
    else:
        raise AssertionError("empty examples must be rejected")
    examples = causal_identifiability(31, 9, "train")
    try:
        diagnose_prompt_conditioning(
            model, examples[:1], torch.device("cpu"), max_perturbation_examples=0
        )
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("non-positive perturbation count must be rejected")
