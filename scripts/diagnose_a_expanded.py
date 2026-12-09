"""Measure A-Expanded routing balance and first/second-step gradient flow."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from agi_ai.expanded import EXPERT_WIDTHS, AExpandedModel
from agi_ai.foundation import HIDDEN_SIZE, FoundationModel


def summarize_routing(
    probabilities: Tensor,
    selected: Tensor,
    expert_widths: tuple[int, ...] = EXPERT_WIDTHS,
    *,
    core_parameters: int = 129_600,
    router_parameters: int = len(EXPERT_WIDTHS) * HIDDEN_SIZE,
) -> dict[str, Any]:
    """Summarize top-1 load, softmax entropy and per-token active parameters."""
    if probabilities.ndim != 2 or probabilities.shape[1] != len(expert_widths):
        raise ValueError("probabilities must have shape [tokens, experts]")
    if selected.ndim != 1 or selected.shape[0] != probabilities.shape[0]:
        raise ValueError("selected must contain one expert index per token")
    if probabilities.shape[0] == 0:
        raise ValueError("routing trace must contain at least one token")
    if selected.min().item() < 0 or selected.max().item() >= len(expert_widths):
        raise ValueError("selected expert index is out of range")

    counts = torch.bincount(selected.cpu(), minlength=len(expert_widths))
    shares = counts.float() / selected.numel()
    entropy = -(probabilities.float().clamp_min(1e-12)
                * probabilities.float().clamp_min(1e-12).log()).sum(-1).mean()
    normalized_entropy = float(entropy / math.log(len(expert_widths)))
    active_expert_parameters = torch.tensor(
        [2 * HIDDEN_SIZE * width for width in expert_widths], dtype=torch.float64
    )
    average_active = (
        core_parameters + router_parameters
        + float(active_expert_parameters[selected.cpu()].mean())
    )
    return {
        "tokens": int(selected.numel()),
        "expert_token_counts": counts.tolist(),
        "expert_token_shares": shares.tolist(),
        "dead_expert_count": int((counts == 0).sum().item()),
        "max_expert_load_share": float(shares.max().item()),
        "router_entropy_nats": float(entropy.item()),
        "normalized_router_entropy": normalized_entropy,
        "average_unique_active_parameters_per_token": round(average_active),
        "active_parameter_fraction_of_total": average_active / (
            core_parameters + router_parameters
            + sum(2 * HIDDEN_SIZE * width for width in expert_widths)
        ),
    }


@torch.no_grad()
def collect_routing(model: AExpandedModel, input_ids: Tensor) -> dict[str, Any]:
    """Trace the actual recurrent state and top-1 decisions without changing weights."""
    batch_size = input_ids.shape[0]
    state = model.core.embedding.weight.new_zeros((batch_size, HIDDEN_SIZE))
    probability_rows = []
    selected_rows = []
    for token_ids in input_ids.unbind(dim=1):
        embedding = model.core.embedding(token_ids)
        low_rank = state @ model.core.recurrent_down.t()
        recurrent_delta = low_rank @ model.core.recurrent_up.t()
        gain = model.core.recurrent_gain
        preactivation = embedding + gain * state + gain * recurrent_delta
        probabilities = torch.softmax(preactivation @ model.router.t(), dim=-1)
        selected = probabilities.argmax(dim=-1)
        probability_rows.append(probabilities)
        selected_rows.append(selected)
        expansion_delta = model._route_expansion(preactivation)
        state = torch.tanh(preactivation + expansion_delta)
    return summarize_routing(
        torch.cat(probability_rows, dim=0),
        torch.cat(selected_rows, dim=0),
        core_parameters=model.core.count_parameters(),
        router_parameters=model.router.numel(),
    )


def _tensor_gradient(parameter: Tensor) -> dict[str, Any]:
    gradient = parameter.grad
    if gradient is None:
        return {"present": False, "norm": None, "nonzero": 0}
    return {
        "present": True,
        "norm": float(gradient.detach().float().norm().item()),
        "nonzero": int(torch.count_nonzero(gradient).item()),
    }


def gradient_snapshot(model: AExpandedModel) -> dict[str, Any]:
    return {
        "router": _tensor_gradient(model.router),
        "experts": [
            {
                "expert": index,
                "down": _tensor_gradient(expert.down),
                "up": _tensor_gradient(expert.up),
            }
            for index, expert in enumerate(model.experts)
        ],
        "core_embedding": _tensor_gradient(model.core.embedding.weight),
    }


def run_diagnostic(\n    seed: int, batch_size: int, sequence_length: int, up_init_std: float = 0.0\n) -> dict[str, Any]:
    if batch_size < 1 or sequence_length < 2:
        raise ValueError("batch_size must be positive and sequence_length at least 2")
    if not math.isfinite(up_init_std) or up_init_std < 0:
        raise ValueError("up_init_std must be finite and non-negative")
    torch.manual_seed(seed)
    model = AExpandedModel()
    if up_init_std > 0:
        for expert in model.experts:
            torch.nn.init.normal_(expert.up, mean=0.0, std=up_init_std)
    input_ids = torch.randint(0, 256, (batch_size, sequence_length), dtype=torch.long)
    routing = collect_routing(model, input_ids)
    core_reference = FoundationModel(recurrent_gain=model.core.recurrent_gain)
    core_reference.load_state_dict(model.core.state_dict())
    model.eval()
    core_reference.eval()
    with torch.no_grad():
        expanded_logits, expanded_state = model(input_ids)
        core_logits, core_state = core_reference(input_ids)
        logit_delta = float(
            (expanded_logits - core_logits).norm().item()
            / max(core_logits.norm().item(), 1e-12)
        )
        state_delta = float(
            (expanded_state - core_state).norm().item()
            / max(core_state.norm().item(), 1e-12)
        )
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    gradients = []
    losses = []

    for step in (1, 2):
        model.train()
        logits, _ = model(input_ids)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, 256),
            input_ids[:, 1:].reshape(-1),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        losses.append(float(loss.detach().item()))
        gradients.append(gradient_snapshot(model))
        if step == 1:
            optimizer.step()

    return {
        "experiment": "a_expanded_route_gradient_diagnostic_v1",
        "seed": seed,
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "up_init_std": up_init_std,
        "initial_function_relative_logit_delta": logit_delta,
        "initial_function_relative_state_delta": state_delta,
        "parameter_manifest": {
            **model.parameter_manifest(),
            "core_function_preserved_at_initialization": up_init_std == 0.0,
        },
        "routing": routing,
        "gradient_steps": [
            {"step": 1, "loss": losses[0], "gradients": gradients[0]},
            {"step": 2, "loss": losses[1], "gradients": gradients[1]},
        ],
        "interpretation_fields": {
            "first_step_zero_up_initialization": True,
            "second_step_after_one_sgd_update": True,
            "capability_claim": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--up-init-std", type=float, default=0.0)
    parser.add_argument("--report", type=Path, default=Path("artifacts/a-expanded/diagnostics.json"))
    args = parser.parse_args()
    report = run_diagnostic(args.seed, args.batch_size, args.sequence_length, args.up_init_std)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "report": str(args.report),
        "parameters": report["parameter_manifest"]["trainable_scalars"],
        "up_init_std": report["up_init_std"],
        "initial_function_relative_logit_delta": report["initial_function_relative_logit_delta"],
        "initial_function_relative_state_delta": report["initial_function_relative_state_delta"],
        "routing": report["routing"],
        "step1_router_grad": report["gradient_steps"][0]["gradients"]["router"],
        "step2_router_grad": report["gradient_steps"][1]["gradients"]["router"],
        "step1_expert_gradients": report["gradient_steps"][0]["gradients"]["experts"],
        "step2_expert_gradients": report["gradient_steps"][1]["gradients"]["experts"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
