"""Controlled auxiliary-supervision ablation for synthetic key/value retrieval."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch import nn

from agi_ai.architecture_modules import instantiate_candidate
from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates
from scripts.run_g1_candidate import encode
from scripts.run_retrieval_diagnostic import (
    _set_training_retrieval_index, _metrics, build_retrieval_examples,
)

ARMS = ("M0", "M1", "M2", "M3")


class RetrievalAuxiliaryHeads(nn.Module):
    """Position classifier and pointer scorer over prompt hidden states."""
    def __init__(self, width: int, max_facts: int = 12) -> None:
        super().__init__()
        self.position = nn.Linear(width, max_facts)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        prompt_length: int,
        value_query_start: int,
        value_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prompt_hidden = hidden[:, :prompt_length]
        value_query_hidden = hidden[:, value_query_start : value_query_start + value_length]
        if value_query_hidden.shape[1] != value_length:
            raise ValueError("value query positions exceed the teacher-forced hidden sequence")
        query = self.query(value_query_hidden)
        keys = self.key(prompt_hidden)
        pointer_scores = torch.matmul(query, keys.transpose(-1, -2)) / (hidden.shape[-1] ** 0.5)
        position_logits = self.position(prompt_hidden[:, -1])
        return position_logits, pointer_scores


def target_copy_positions(prompt: str, target_value: str) -> list[int]:
    """Return byte offsets of the unique gold value in the source prompt."""
    raw = prompt.encode("utf-8")
    value = target_value.encode("ascii")
    start = raw.find(value)
    if start < 0 or raw.find(value, start + 1) >= 0:
        raise ValueError("target value must occur exactly once in source prompt")
    return list(range(start, start + len(value)))


def compute_example_loss(model: nn.Module, heads: RetrievalAuxiliaryHeads,
                         example, arm: str, device: torch.device,
                         localization_weight: float, copy_weight: float) -> tuple[torch.Tensor, dict[str, float]]:
    prompt = encode(example.prompt, device)
    target = encode(example.target + "\n", device)
    sequence = torch.cat((prompt, target[:-1])).unsqueeze(0)
    captured: list[torch.Tensor] = []
    hook = model.output_norm.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
    logits = model(sequence)
    hook.remove()
    hidden = captured[0]
    selected = logits[0, prompt.numel() - 1 : prompt.numel() - 1 + target.numel()]
    autoregressive = F.cross_entropy(selected, target)
    zero = autoregressive.new_zeros(())
    loc_loss, copy_loss = zero, zero
    if arm in {"M1", "M3"}:
        position_logits, _ = heads(hidden, prompt.numel())
        label = torch.tensor([int(example.metadata["target_index"])], device=device)
        loc_loss = F.cross_entropy(position_logits, label)
    if arm in {"M2", "M3"}:
        target_value = example.metadata["target_value"]
        _, pointer_scores = heads(
            hidden,
            prompt.numel(),
            prompt.numel() - 1 + example.target.encode("ascii").find(target_value.encode("ascii")),
            len(target_value.encode("ascii")),
        )
        source_positions = target_copy_positions(example.prompt, target_value)
        indices = torch.tensor(source_positions, dtype=torch.long, device=device)
        copy_loss = F.cross_entropy(pointer_scores[0], indices)
    total = autoregressive
    if arm in {"M1", "M3"}:
        total = total + localization_weight * loc_loss
    if arm in {"M2", "M3"}:
        total = total + copy_weight * copy_loss
    return total, {"ar": float(autoregressive.detach()), "loc": float(loc_loss.detach()),
                   "copy": float(copy_loss.detach())}


def run(arm: str, seed: int, steps: int, batch_size: int,
        localization_weight: float = 0.1, copy_weight: float = 0.1) -> dict[str, object]:
    if arm not in ARMS or seed not in (17, 29, 43) or min(steps, batch_size) < 1:
        raise ValueError("invalid arm, seed, steps, or batch size")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device = torch.device("cpu")
    candidate = next(row for row in compile_portfolio(generate_candidates())
                    if row["candidate_id"] == "EPI-005")
    model = instantiate_candidate(candidate).to(device)
    heads = RetrievalAuxiliaryHeads(model.width).to(device)
    train = build_retrieval_examples(seed, "train", 32)
    ood = build_retrieval_examples(seed, "ood", 32)
    _set_training_retrieval_index(model, candidate, train, device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + (list(heads.parameters()) if arm != "M0" else []),
        lr=1e-3,
    )
    model.train()
    if arm != "M0":
        heads.train()
    losses = []
    started = time.perf_counter()
    for step in range(steps):
        batch = random.choices(train, k=batch_size)
        optimizer.zero_grad(set_to_none=True)
        batch_losses = [compute_example_loss(model, heads, row, arm, device,
                         localization_weight, copy_weight)[0] for row in batch]
        loss = torch.stack(batch_losses).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(list(model.parameters()) + (list(heads.parameters()) if arm != "M0" else []), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    train_seconds = time.perf_counter() - started
    _set_training_retrieval_index(model, candidate, train, device)
    model.eval(); heads.eval()
    # Primary autoregressive metrics use the same decoder as diagnostic v1.
    train_metrics = _metrics(model, train, device)
    ood_metrics = _metrics(model, ood, device)
    return {
        "schema_version": "retrieval-ablation-v1", "candidate_id": "EPI-005",
        "arm": arm, "seed": seed, "steps": steps, "batch_size": batch_size,
        "localization_weight": localization_weight, "copy_weight": copy_weight,
        "base_parameters": model.trainable_parameter_count(),
        "auxiliary_parameters": sum(parameter.numel() for parameter in heads.parameters() if parameter.requires_grad) if arm != "M0" else 0,
        "train": train_metrics, "ood": ood_metrics,
        "optimization": {"seconds": train_seconds, "first_loss": losses[0],
                         "last_loss": losses[-1]},
        "warning": "Synthetic retrieval ablation; not a general language or intelligence benchmark.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=(17, 29, 43), required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--localization-weight", type=float, default=0.1)
    parser.add_argument("--copy-weight", type=float, default=0.1)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.arm, args.seed, args.steps, args.batch_size,
                 args.localization_weight, args.copy_weight)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"arm": args.arm, "seed": args.seed,
                      "ood_copy": result["ood"]["value_copy_exact_match"],
                      "ood_joint": result["ood"]["joint_exact_match"]}))


if __name__ == "__main__":
    main()
