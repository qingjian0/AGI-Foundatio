from __future__ import annotations

import torch

from agi_ai.benchmark import causal_identifiability
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel
from agi_ai.uagi_023_component_ablation import diagnose_component_ablation


def test_uagi023_ablation_restores_candidate_a_parameters() -> None:
    torch.manual_seed(41)
    model = FoundationModel()
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    examples = causal_identifiability(17, 9, "train")[:2]
    result = diagnose_component_ablation(model, examples, torch.device("cpu"))
    assert set(result["interventions"]) == {
        "input_embedding_output_zeroed",
        "recurrent_transition_zeroed",
        "episodic_memory_read_zeroed",
    }
    assert result["interventions"]["episodic_memory_read_zeroed"]["status"] == "not_applicable"
    assert all(torch.equal(before[name], value) for name, value in model.named_parameters())


def test_uagi023_memory_candidate_has_reversible_memory_intervention() -> None:
    torch.manual_seed(43)
    model = FoundationMemoryModel()
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    examples = causal_identifiability(29, 9, "train")[:2]
    result = diagnose_component_ablation(model, examples, torch.device("cpu"))
    memory = result["interventions"]["episodic_memory_read_zeroed"]
    assert "mean_target_nll" in memory
    assert "delta_nll_vs_baseline" in memory
    assert all(torch.equal(before[name], value) for name, value in model.named_parameters())


def test_uagi023_restores_training_mode_and_rejects_empty_input() -> None:
    model = FoundationModel()
    model.train()
    examples = causal_identifiability(31, 9, "train")[:1]
    diagnose_component_ablation(model, examples, torch.device("cpu"))
    assert model.training is True
    try:
        diagnose_component_ablation(model, [], torch.device("cpu"))
    except ValueError as exc:
        assert "non-empty" in str(exc)
    else:
        raise AssertionError("empty examples must be rejected")
