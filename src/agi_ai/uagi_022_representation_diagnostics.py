"""Measure input-conditioned hidden-state and next-byte output sensitivity."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from agi_ai.benchmark import TaskExample


def _forward_signature(model: nn.Module, prompt: str, device: torch.device):
    token_ids = torch.tensor(
        list(prompt.encode("utf-8")), dtype=torch.long, device=device
    ).unsqueeze(0)
    if token_ids.shape[1] == 0:
        raise ValueError("prompt must be non-empty")
    output = model(token_ids)
    logits = output[0][:, -1, :].float()
    state = output[1].float()
    probabilities = torch.softmax(logits, dim=-1)
    return state.squeeze(0), probabilities.squeeze(0)


def _js_divergence(left: torch.Tensor, right: torch.Tensor) -> float:
    left = left.clamp_min(1e-12)
    right = right.clamp_min(1e-12)
    middle = 0.5 * (left + right)
    value = 0.5 * (
        torch.sum(left * (left.log() - middle.log()))
        + torch.sum(right * (right.log() - middle.log()))
    )
    return float(value.clamp_min(0.0).cpu())


def _pairwise_mean(values: list[torch.Tensor], metric) -> float:
    pairs = [
        metric(values[i], values[j])
        for i in range(len(values))
        for j in range(i + 1, len(values))
    ]
    return math.fsum(pairs) / len(pairs) if pairs else 0.0


def _rms_distance(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(torch.mean((left - right) ** 2).sqrt().cpu())


def _cosine_distance(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((1.0 - torch.nn.functional.cosine_similarity(
        left.unsqueeze(0), right.unsqueeze(0), dim=-1
    )[0]).cpu())


def _perturb_ascii_byte(prompt: str, fraction: float) -> tuple[str, int, int] | None:
    raw = bytearray(prompt.encode("utf-8"))
    eligible = [
        index for index, value in enumerate(raw)
        if 48 <= value <= 57 or 65 <= value <= 90 or 97 <= value <= 122
    ]
    if not eligible:
        return None
    target = int((len(raw) - 1) * fraction)
    index = min(eligible, key=lambda item: abs(item - target))
    original = raw[index]
    if 48 <= original <= 57:
        replacement = 48 + ((original - 48 + 1) % 10)
    elif 65 <= original <= 90:
        replacement = 65 + ((original - 65 + 1) % 26)
    else:
        replacement = 97 + ((original - 97 + 1) % 26)
    raw[index] = replacement
    return bytes(raw).decode("utf-8"), index, replacement


@torch.no_grad()
def diagnose_prompt_conditioning(
    model: nn.Module,
    examples: list[TaskExample],
    device: torch.device,
    *,
    max_perturbation_examples: int = 3,
) -> dict[str, Any]:
    """Measure final-state separation and controlled same-length input sensitivity.

    The metrics are descriptive diagnostics, not proof of semantic understanding.
    """
    if not examples:
        raise ValueError("examples must be non-empty")
    if max_perturbation_examples < 1:
        raise ValueError("max_perturbation_examples must be positive")

    was_training = model.training
    model.eval()
    try:
        signatures = [
            _forward_signature(model, item.prompt, device)
            for item in examples
        ]
        states = [item[0] for item in signatures]
        distributions = [item[1] for item in signatures]
        mean_state_norm = math.fsum(
            float(state.norm().cpu()) for state in states
        ) / len(states)
        mean_entropy = math.fsum(
            float((-(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum()).cpu())
            for p in distributions
        ) / len(distributions)
        perturbation_rows = []
        fractions = (0.25, 0.5, 0.75)
        selected = examples[:max_perturbation_examples]
        for item in selected:
            base_state, base_distribution = _forward_signature(
                model, item.prompt, device
            )
            for fraction in fractions:
                changed = _perturb_ascii_byte(item.prompt, fraction)
                if changed is None:
                    continue
                changed_prompt, byte_index, replacement = changed
                changed_state, changed_distribution = _forward_signature(
                    model, changed_prompt, device
                )
                perturbation_rows.append({
                    "example_index": examples.index(item),
                    "fraction": fraction,
                    "byte_index": byte_index,
                    "replacement_byte": replacement,
                    "state_rms_delta": _rms_distance(base_state, changed_state),
                    "next_byte_js_nats": _js_divergence(
                        base_distribution, changed_distribution
                    ),
                })

        return {
            "examples": len(examples),
            "hidden_size": int(states[0].numel()),
            "mean_final_state_norm": mean_state_norm,
            "pairwise_final_state_rms_distance": _pairwise_mean(
                states, _rms_distance
            ),
            "pairwise_final_state_cosine_distance": _pairwise_mean(
                states, _cosine_distance
            ),
            "pairwise_next_byte_js_nats": _pairwise_mean(
                distributions, _js_divergence
            ),
            "mean_next_byte_entropy_nats": mean_entropy,
            "controlled_perturbations": perturbation_rows,
            "perturbation_count": len(perturbation_rows),
            "mean_perturbation_state_rms_delta": (
                math.fsum(row["state_rms_delta"] for row in perturbation_rows)
                / len(perturbation_rows) if perturbation_rows else 0.0
            ),
            "mean_perturbation_next_byte_js_nats": (
                math.fsum(row["next_byte_js_nats"] for row in perturbation_rows)
                / len(perturbation_rows) if perturbation_rows else 0.0
            ),
            "interpretation_guardrail": (
                "State/output sensitivity is a necessary diagnostic signal, not "
                "semantic comprehension. Small changes can reflect token-level "
                "sensitivity; causal attribution requires controlled follow-up tests."
            ),
        }
    finally:
        model.train(was_training)
