#!/usr/bin/env python3
"""Train an exact-budget Foundation candidate on a local UTF-8 text corpus."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn

from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=("a", "b"), required=True)
    parser.add_argument("--text", type=Path, required=True, help="Local UTF-8 training text")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--checkpoint", type=Path, default=Path("foundation-checkpoint.pt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps < 1 or args.sequence_length < 1 or args.batch_size < 1:
        raise SystemExit("steps, sequence-length, and batch-size must be positive")
    if not args.text.is_file():
        raise SystemExit(f"training corpus not found: {args.text}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    raw = args.text.read_bytes()
    data = torch.tensor(list(raw), dtype=torch.long, device=args.device)
    required = args.sequence_length + 1
    if data.numel() < required:
        raise SystemExit(f"corpus needs at least {required} UTF-8 bytes")

    model = FoundationModel() if args.candidate == "a" else FoundationMemoryModel()
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    generator = torch.Generator(device=args.device)
    generator.manual_seed(args.seed)
    started = time.perf_counter()
    total_bytes = 0
    last_loss = float("nan")

    model.train()
    for step in range(1, args.steps + 1):
        starts = torch.randint(
            0,
            data.numel() - args.sequence_length,
            (args.batch_size,),
            generator=generator,
            device=args.device,
        )
        batch = torch.stack([data[int(start) : int(start) + required] for start in starts])
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        result = model(inputs)
        logits = result[0]
        loss = nn.functional.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        last_loss = float(loss.detach().cpu())
        total_bytes += args.batch_size * args.sequence_length

        if step % args.log_every == 0 or step == args.steps:
            elapsed = max(time.perf_counter() - started, 1e-9)
            bits_per_byte = last_loss / 0.6931471805599453
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss_nats_per_byte": last_loss,
                        "bits_per_byte": bits_per_byte,
                        "bytes_per_second": total_bytes / elapsed,
                        "trainable_parameters": model.count_parameters(),
                        "candidate": args.candidate,
                        "seed": args.seed,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "candidate": args.candidate,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": vars(args) | {"text": str(args.text), "checkpoint": str(args.checkpoint)},
            "trainable_parameters": model.count_parameters(),
            "final_loss_nats_per_byte": last_loss,
        },
        args.checkpoint,
    )
    print(json.dumps({"checkpoint": str(args.checkpoint), "status": "saved"}), flush=True)


if __name__ == "__main__":
    main()
