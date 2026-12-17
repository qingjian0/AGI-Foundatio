"""Matched-token-budget trainer for AGI-10M reference and family candidates.

Reads large UTF-8 corpora as raw bytes through mmap and samples windows on
demand, rather than materializing the complete corpus in Python objects.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import random
import time
from pathlib import Path
from typing import Any, Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from agi_ai.linear_attention_family import LinearAttentionFamilyModel
from agi_ai.rwkv_family import RWKVFamilyModel
from agi_ai.scale10m import EpisodicMemory10M, Recurrent10M, Transformer10M
from agi_ai.ssm_family import DiagonalSSMFamilyModel
from agi_ai.transformer_family import TransformerFamilyModel

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json"
TARGET_PARAMETERS = 10_000_000
SUPPORTED_CANDIDATES = (
    "R10", "M10", "T10",
    "F10-TRF-026", "F10-SSM-001", "F10-RWKV-003", "F10-LIN-019",
)


def corpus_sha256(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Hash a potentially large corpus in bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


class ByteCorpus:
    """Read-only mmap corpus with deterministic contiguous 90/5/5 splits."""

    def __init__(
        self,
        path: Path,
        train_fraction: float = 0.90,
        validation_fraction: float = 0.05,
    ) -> None:
        self.path = path
        self.handle = path.open("rb")
        self.size_bytes = path.stat().st_size
        if self.size_bytes < 3:
            self.handle.close()
            raise ValueError("corpus must contain at least three bytes")
        if not 0.0 < train_fraction < 1.0:
            self.handle.close()
            raise ValueError("train_fraction must be in (0, 1)")
        if not 0.0 < validation_fraction < 1.0:
            self.handle.close()
            raise ValueError("validation_fraction must be in (0, 1)")
        if train_fraction + validation_fraction >= 1.0:
            self.handle.close()
            raise ValueError("train_fraction + validation_fraction must be below 1")
        self.train_end = int(self.size_bytes * train_fraction)
        self.validation_end = int(self.size_bytes * (train_fraction + validation_fraction))
        self.mapping = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.mapping.close()
        self.handle.close()

    def bounds(self, split: str) -> tuple[int, int]:
        if split == "train":
            return 0, self.train_end
        if split == "validation":
            return self.train_end, self.validation_end
        if split == "test":
            return self.validation_end, self.size_bytes
        raise ValueError(f"unknown split: {split}")

    def sample_start(self, split: str, sequence_length: int, rng: random.Random) -> int:
        start, end = self.bounds(split)
        max_start = end - sequence_length - 1
        if max_start < start:
            raise ValueError(
                f"{split} split has {end - start} bytes; at least "
                f"{sequence_length + 1} are required"
            )
        return rng.randint(start, max_start)

    def sample_batch(
        self,
        split: str,
        batch_size: int,
        sequence_length: int,
        rng: random.Random,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        if batch_size < 1 or sequence_length < 1:
            raise ValueError("batch_size and sequence_length must be positive")
        rows = []
        for _ in range(batch_size):
            start = self.sample_start(split, sequence_length, rng)
            raw = bytearray(self.mapping[start : start + sequence_length + 1])
            rows.append(torch.frombuffer(raw, dtype=torch.uint8).to(torch.long))
        batch = torch.stack(rows).to(device)
        return batch[:, :-1], batch[:, 1:]


def training_steps(token_budget: int, batch_size: int, sequence_length: int) -> int:
    """Return steps for an exact target-byte budget; reject partial final steps."""
    if min(token_budget, batch_size, sequence_length) < 1:
        raise ValueError("token_budget, batch_size, and sequence_length must be positive")
    tokens_per_step = batch_size * sequence_length
    if token_budget % tokens_per_step:
        raise ValueError(
            f"token_budget {token_budget} must be divisible by "
            f"batch_size * sequence_length ({tokens_per_step})"
        )
    return token_budget // tokens_per_step


def build_model(candidate_id: str) -> nn.Module:
    """Instantiate one of three 10M references or four family-native candidates."""
    if candidate_id == "R10":
        return Recurrent10M()
    if candidate_id == "M10":
        return EpisodicMemory10M()
    if candidate_id == "T10":
        return Transformer10M()
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    row = next(
        (item for item in registry["candidates"] if item["candidate_id"] == candidate_id),
        None,
    )
    if row is None:
        raise ValueError(f"candidate not found in family-native registry: {candidate_id}")
    factories = {
        "F10-TRF-026": TransformerFamilyModel,
        "F10-SSM-001": DiagonalSSMFamilyModel,
        "F10-RWKV-003": RWKVFamilyModel,
        "F10-LIN-019": LinearAttentionFamilyModel,
    }
    factory = factories.get(candidate_id)
    if factory is None:
        raise ValueError(f"candidate has no training adapter: {candidate_id}")
    return factory(row)


def forward_logits(model: nn.Module, input_ids: Tensor) -> Tensor:
    """Normalize reference models returning tuples and family models returning logits."""
    output = model(input_ids)
    logits = output[0] if isinstance(output, tuple) else output
    if not isinstance(logits, Tensor) or logits.ndim != 3 or logits.shape[-1] != 256:
        raise RuntimeError("candidate must return logits shaped [batch, sequence, 256]")
    return logits


def optimizer_for(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Use the same AdamW grouping rule for every candidate."""
    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def scheduled_learning_rate(
    step: int,
    total_steps: int,
    base_learning_rate: float,
    warmup_ratio: float,
) -> float:
    """Shared linear warmup + cosine decay to 10% of the base learning rate."""
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    if step < warmup_steps:
        return base_learning_rate * (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps - 1)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_learning_rate * (0.1 + 0.9 * cosine)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    corpus: ByteCorpus,
    split: str,
    *,
    batch_size: int,
    sequence_length: int,
    batches: int,
    seed: int,
    device: torch.device,
) -> dict[str, float | int]:
    """Measure next-byte cross-entropy on a deterministic held-out sample."""
    if batches < 1:
        raise ValueError("evaluation batches must be positive")
    rng = random.Random(seed)
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for _ in range(batches):
        inputs, targets = corpus.sample_batch(
            split, batch_size, sequence_length, rng, device
        )
        logits = forward_logits(model, inputs)
        loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
        token_count = targets.numel()
        total_loss += float(loss) * token_count
        total_tokens += token_count
    mean_loss = total_loss / total_tokens
    return {
        "loss_nats_per_byte": mean_loss,
        "bits_per_byte": mean_loss / math.log(2.0),
        "perplexity_per_byte": math.exp(min(mean_loss, 20.0)),
        "tokens_evaluated": total_tokens,
    }


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    if args.candidate not in SUPPORTED_CANDIDATES:
        raise ValueError(f"unsupported candidate: {args.candidate}")
    if args.threads < 1 or not 0.0 < args.warmup_ratio < 1.0:
        raise ValueError("threads must be positive and warmup_ratio must be in (0, 1)")
    if not args.corpus.is_file():
        raise FileNotFoundError(f"corpus not found: {args.corpus}")
    steps = training_steps(args.token_budget, args.batch_size, args.sequence_length)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is unavailable")

    model = build_model(args.candidate).to(device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    relative_error = abs(parameter_count - TARGET_PARAMETERS) / TARGET_PARAMETERS
    if relative_error > 0.01:
        raise RuntimeError(
            f"{args.candidate} has {parameter_count:,} parameters; outside 10M ±1%"
        )
    optimizer = optimizer_for(model, args.learning_rate, args.weight_decay)
    corpus_hash = args.corpus_sha256 or corpus_sha256(args.corpus)
    started = time.perf_counter()
    last_loss = float("nan")
    last_grad_norm = float("nan")
    last_logits_mean = float("nan")
    last_logits_std = float("nan")
    last_logits_abs_max = float("nan")
    embedding_std = float(model.embedding.weight.detach().std().cpu())
    processed_tokens = 0
    train_rng = random.Random(args.seed)
    log_interval = max(1, steps // 10)

    with ByteCorpus(args.corpus) as corpus:
        for split in ("train", "validation", "test"):
            corpus.sample_start(split, args.sequence_length, random.Random(args.seed))
        model.train()
        for step in range(steps):
            learning_rate = scheduled_learning_rate(
                step, steps, args.learning_rate, args.warmup_ratio
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            inputs, targets = corpus.sample_batch(
                "train", args.batch_size, args.sequence_length, train_rng, device
            )
            optimizer.zero_grad(set_to_none=True)
            logits = forward_logits(model, inputs)
            logits_stats = logits.detach().float()
            last_logits_mean = float(logits_stats.mean().cpu())
            last_logits_std = float(logits_stats.std().cpu())
            last_logits_abs_max = float(logits_stats.abs().max().cpu())
            loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at step {step + 1}")
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError(f"non-finite gradient at step {step + 1}")
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            last_loss = float(loss.detach().cpu())
            last_grad_norm = float(grad_norm.detach().cpu())
            processed_tokens += targets.numel()
            if (step + 1) % log_interval == 0 or step + 1 == steps:
                elapsed = max(time.perf_counter() - started, 1e-9)
                print(json.dumps({
                    "candidate": args.candidate,
                    "seed": args.seed,
                    "step": step + 1,
                    "total_steps": steps,
                    "tokens_processed": processed_tokens,
                    "loss_nats_per_byte": last_loss,
                    "bits_per_byte": last_loss / math.log(2.0),
                    "learning_rate": learning_rate,
                    "gradient_norm_pre_clip": last_grad_norm,
                    "logits_mean": last_logits_mean,
                    "logits_std": last_logits_std,
                    "logits_abs_max": last_logits_abs_max,
                    "embedding_weight_std": embedding_std,
                    "tokens_per_second": processed_tokens / elapsed,
                }), flush=True)

        validation = evaluate(
            model, corpus, "validation",
            batch_size=args.batch_size, sequence_length=args.sequence_length,
            batches=args.eval_batches, seed=args.seed + 10_000, device=device,
        )
        test = evaluate(
            model, corpus, "test",
            batch_size=args.batch_size, sequence_length=args.sequence_length,
            batches=args.eval_batches, seed=args.seed + 20_000, device=device,
        )

    elapsed = max(time.perf_counter() - started, 1e-9)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "protocol": "agi-10m-matched-byte-lm-v1",
        "candidate": args.candidate,
        "seed": args.seed,
        "model_parameters": parameter_count,
        "parameter_error_pct": relative_error * 100.0,
        "corpus": {
            "path_label": args.corpus.name,
            "size_bytes": args.corpus.stat().st_size,
            "sha256": corpus_hash,
            "tokenizer": "identity_utf8_byte_v1",
            "split_policy": {"train": 0.90, "validation": 0.05, "test": 0.05},
        },
        "training": {
            "token_budget": args.token_budget,
            "tokens_processed": processed_tokens,
            "batch_size": args.batch_size,
            "sequence_length": args.sequence_length,
            "steps": steps,
            "optimizer": "AdamW",
            "betas": [0.9, 0.95],
            "epsilon": 1e-8,
            "weight_decay_matrix_tensors": args.weight_decay,
            "weight_decay_vectors": 0.0,
            "gradient_clip_norm": 1.0,
            "learning_rate": args.learning_rate,
            "schedule": "linear_warmup_then_cosine_to_10_percent",
            "warmup_ratio": args.warmup_ratio,
            "precision": "float32",
            "device": str(device),
            "threads": args.threads,
            "elapsed_seconds": elapsed,
            "mean_training_tokens_per_second": processed_tokens / elapsed,
            "last_training_loss_nats_per_byte": last_loss,
            "last_gradient_norm_pre_clip": last_grad_norm,
            "last_logits_mean": last_logits_mean,
            "last_logits_std": last_logits_std,
            "last_logits_abs_max": last_logits_abs_max,
            "embedding_weight_std": embedding_std,
        },
        "validation": validation,
        "test": test,
        "training_run_status": "completed",
        "capability_claim": "none; byte-language-model training pilot only",
    }
    torch.save({
        "candidate": args.candidate,
        "seed": args.seed,
        "model_state_dict": model.state_dict(),
        "parameter_count": parameter_count,
        "corpus_sha256": corpus_hash,
        "training_config": report["training"],
    }, args.checkpoint)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "candidate": args.candidate,
        "seed": args.seed,
        "tokens_processed": processed_tokens,
        "validation_bits_per_byte": validation["bits_per_byte"],
        "test_bits_per_byte": test["bits_per_byte"],
        "report": str(args.report),
        "checkpoint": str(args.checkpoint),
        "status": "completed",
    }), flush=True)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=SUPPORTED_CANDIDATES, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--corpus-sha256", default=None)
    parser.add_argument("--token-budget", type=int, default=262_144)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.02)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--checkpoint", type=Path, default=Path("agi-10m-checkpoint.pt"))
    parser.add_argument("--report", type=Path, default=Path("agi-10m-training-report.json"))
    return parser.parse_args()


def main() -> None:
    run_training(parse_args())


if __name__ == "__main__":
    main()
