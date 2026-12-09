"""Controlled component ablations for the UAGI-023 causal pathway diagnostic."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from agi_ai.benchmark import TaskExample
from agi_ai.training import example_loss


def _mean_target_nll(model: nn.Module, examples: list[TaskExample], device: torch.device) -> float:
    values = [float(example_loss(model, item, device).detach().cpu()) for item in examples]
    return math.fsum(values) / len(values)


def _with_zeroed_parameters(model: nn.Module, names: tuple[str, ...], run: Callable[[], float]) -> float:
    parameters = dict(model.named_parameters())
    missing = [name for name in names if name not in parameters]
    if missing:
        raise ValueError(f"model does not expose intervention parameters: {missing}")
    backups = {name: parameters[name].detach().clone() for name in names}
    try:
        with torch.no_grad():
            for name in names:
                parameters[name].zero_()
        return run()
    finally:
        with torch.no_grad():
            for name, value in backups.items():
                parameters[name].copy_(value)


@torch.no_grad()
def diagnose_component_ablation(model: nn.Module, examples: list[TaskExample], device: torch.device) -> dict[str, Any]:
    """Measure target-NLL changes after reversible, one-component interventions."""
    if not examples:
        raise ValueError("examples must be non-empty")
    was_training = model.training
    model.eval()
    try:
        baseline = _mean_target_nll(model, examples, device)
        results: dict[str, Any] = {"baseline_mean_target_nll": baseline, "interventions": {}}

        def record(name: str, value: float) -> None:
            results["interventions"][name] = {
                "mean_target_nll": value,
                "delta_nll_vs_baseline": value - baseline,
            }

        def zero_embedding() -> float:
            handle = model.embedding.register_forward_hook(
                lambda _module, _inputs, output: torch.zeros_like(output)
            )
            try:
                return _mean_target_nll(model, examples, device)
            finally:
                handle.remove()

        record("input_embedding_output_zeroed", zero_embedding())

        if hasattr(model, "recurrent_down") and hasattr(model, "recurrent_up"):
            recurrent_names = ("recurrent_down", "recurrent_up")
        elif hasattr(model, "recurrent"):
            recurrent_names = ("recurrent",)
        else:
            recurrent_names = ()
        if recurrent_names:
            record("recurrent_transition_zeroed", _with_zeroed_parameters(
                model, recurrent_names, lambda: _mean_target_nll(model, examples, device)
            ))

        if hasattr(model, "_read_memory"):
            original_read = model._read_memory
            try:
                model._read_memory = lambda state, memory: torch.zeros_like(state)
                record("episodic_memory_read_zeroed", _mean_target_nll(model, examples, device))
            finally:
                model._read_memory = original_read
        else:
            results["interventions"]["episodic_memory_read_zeroed"] = {
                "status": "not_applicable",
                "reason": "candidate has no episodic-memory read path",
            }

        results["interpretation_guardrail"] = (
            "Ablation delta measures dependence on a computational pathway for "
            "this tiny evaluation set. It is not a causal proof of semantic "
            "reasoning; interactions and distribution effects require replication."
        )
        return results
    finally:
        model.train(was_training)
