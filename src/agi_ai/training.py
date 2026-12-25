"""Shared byte-level task training and autoregressive decoding utilities."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from agi_ai.benchmark import TaskExample


def _encode(text: str, device: torch.device) -> Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long, device=device)


def example_loss(model: nn.Module, example: TaskExample, device: torch.device) -> Tensor:
    """Teacher-force target bytes; score target only, never the supplied prompt."""
    target = _encode(example.target + "\n", device)
    prompt = _encode(example.prompt, device)
    if prompt.numel() == 0 or target.numel() == 0:
        raise ValueError("prompt and target must be non-empty")
    inputs = torch.cat((prompt, target[:-1])).unsqueeze(0)
    logits = model(inputs)[0]
    target_logits = logits[0, prompt.numel() - 1 : prompt.numel() + target.numel() - 1]
    return nn.functional.cross_entropy(target_logits, target)


@torch.no_grad()
def generate(
    model: nn.Module,
    prompt: str,
    device: torch.device,
    max_new_bytes: int = 32,
) -> str:
    """Greedy autoregressive completion; newline is the explicit stop byte."""
    inputs = _encode(prompt, device).unsqueeze(0)
    result = model(inputs)
    logits = result[0][:, -1, :]
    state = result[1]
    memory = result[2] if len(result) == 3 else None
    generated: list[int] = []
    for _ in range(max_new_bytes):
        token = int(logits.argmax(dim=-1).item())
        if token == 10:
            break
        generated.append(token)
        next_input = torch.tensor([[token]], dtype=torch.long, device=device)
        if memory is None:
            logits, state = model(next_input, state=state)
        else:
            logits, state, memory = model(next_input, state=state, memory=memory)
        logits = logits[:, -1, :]
    return bytes(generated).decode("utf-8", errors="replace")
