"""Minimal, resumable pretraining loop for packed token-ID tensors.

Input format: a 1-D torch tensor of token IDs saved with torch.save.
This is an engineering smoke runner, not a production distributed trainer.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_

from agi_ai.lm100m.model import AGI100MLM, LMConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--small-model", action="store_true",
                        help="Use a tiny model for CI/smoke tests.")
    return parser.parse_args()


def sample_batch(tokens: torch.Tensor, batch_size: int, sequence_length: int,
                 device: torch.device, generator: torch.Generator) -> torch.Tensor:
    max_start = tokens.numel() - sequence_length - 1
    if max_start < 0:
        raise ValueError("token corpus must contain at least sequence_length + 1 tokens")
    starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)
    offsets = torch.arange(sequence_length + 1)
    rows = tokens[starts[:, None] + offsets[None, :]]
    return rows.to(device=device, dtype=torch.long)


def main() -> None:
    args = parse_args()
    if args.steps <= 0 or args.batch_size <= 0 or args.sequence_length <= 0:
        raise ValueError("steps, batch-size and sequence-length must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    # Token IDs are stored as a CPU tensor; weights_only avoids arbitrary pickle loading.
    tokens = torch.load(args.tokens, map_location="cpu", weights_only=True)
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 1:
        raise ValueError("--tokens must contain a 1-D torch.Tensor")
    if tokens.dtype not in (torch.int16, torch.int32, torch.int64, torch.uint16):
        raise ValueError("token tensor must use an integer dtype")

    if args.small_model:
        config = LMConfig(vocab_size=256, max_seq_len=max(args.sequence_length, 8),
                          n_layers=2, hidden_size=32, n_heads=4,
                          ffn_hidden_size=64, dropout=0.0)
    else:
        config = LMConfig(max_seq_len=max(args.sequence_length, 2048))
    if int(tokens.min()) < 0 or int(tokens.max()) >= config.vocab_size:
        raise ValueError("token IDs fall outside configured vocabulary")

    model = AGI100MLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  betas=(0.9, 0.95), weight_decay=0.1)
    start_step = 0
    resume_state = None
    if args.resume:
        state = torch.load(args.checkpoint, map_location=device, weights_only=False)
        resume_state = state
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        torch.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_state" in state:
            torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda_rng_state"]])

    generator = torch.Generator().manual_seed(args.seed)
    if resume_state is not None and "batch_rng_state" in resume_state:
        generator.set_state(resume_state["batch_rng_state"])
    model.train()
    for step in range(start_step, start_step + args.steps):
        batch = sample_batch(tokens, args.batch_size, args.sequence_length,
                             device, generator)
        input_ids = batch[:, :-1]
        labels = input_ids
        optimizer.zero_grad(set_to_none=True)
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=use_bf16):
            output = model(input_ids, labels=labels)
            loss = output["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        grad_norm = clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite gradient norm at step {step}")
        optimizer.step()
        print(f"step={step + 1} loss={loss.item():.6f} grad_norm={float(grad_norm):.4f}")

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": start_step + args.steps,
        "config": config.__dict__,
        "seed": args.seed,
        "torch_rng_state": torch.get_rng_state(),
        "batch_rng_state": generator.get_state(),
    }
    if device.type == "cuda":
        state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(state, args.checkpoint)


if __name__ == "__main__":
    main()
