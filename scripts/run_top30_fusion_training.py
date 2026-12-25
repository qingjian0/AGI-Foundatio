"""Paired F0/F1 training for Top-30 retrieval fusion; F2 reuses each F1 checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from agi_ai.architecture_modules import instantiate_candidate
from agi_ai.fact_slot_fusion import FactSlotFusionModel, build_fusion_batch
from scripts.compile_architecture_candidates import compile_candidate
from scripts.generate_architecture_candidates import generate_candidates
from scripts.top30_retrieval_dataset_v2 import (
    RetrievalExample,
    build_suite,
    manifest_sha256,
    validate_suite,
)

SEEDS = (17, 29, 43)
CONTEXT_LENGTH = 512
LOSS_WEIGHTS = {"lambda_lm": 1.0, "lambda_slot": 0.5, "lambda_unknown": 0.25}


def _configure_determinism() -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _state_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(repr(tuple(value.shape)).encode("ascii"))
        digest.update(bytes(value.reshape(-1).view(torch.uint8).tolist()))
    return digest.hexdigest()


def _make_batch(examples: Sequence[RetrievalExample], device: torch.device) -> dict[str, Any]:
    if not examples:
        raise ValueError("training batch must not be empty")
    metadata = build_fusion_batch([example.prompt for example in examples])
    prompt_bytes = [example.prompt.encode("utf-8") for example in examples]
    target_bytes = [(example.target + "\n").encode("utf-8") for example in examples]
    sequences = [prompt + target for prompt, target in zip(prompt_bytes, target_bytes, strict=True)]
    width = max(map(len, sequences))
    if width > CONTEXT_LENGTH:
        raise ValueError(f"training sequence width {width} exceeds {CONTEXT_LENGTH}")
    input_ids = torch.zeros((len(examples), width), dtype=torch.long, device=device)
    labels = torch.full((len(examples), width), -100, dtype=torch.long, device=device)
    for row, (sequence, prompt, target) in enumerate(
        zip(sequences, prompt_bytes, target_bytes, strict=True)
    ):
        input_ids[row, :len(sequence)] = torch.tensor(list(sequence), dtype=torch.long, device=device)
        labels[row, len(prompt):len(prompt) + len(target)] = torch.tensor(
            list(target), dtype=torch.long, device=device
        )
    answerable = torch.tensor(
        [int(example.metadata["answerable"] == "true") for example in examples],
        dtype=torch.float32, device=device,
    )
    slots = torch.tensor(
        [int(example.metadata["target_index"]) for example in examples],
        dtype=torch.long, device=device,
    )
    return {
        "input_ids": input_ids, "lm_labels": labels, "slot_targets": slots,
        "answerable_targets": answerable, "query_keys": metadata["query_keys"],
        "fact_keys": metadata["fact_keys"], "value_token_ids": metadata["value_token_ids"],
        "answer_positions": metadata["answer_positions"], "sources": metadata["sources"],
        "value_spans": metadata["value_spans"],
    }


def _candidate_model(candidate: dict[str, Any], variant: str, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    width = 92 if variant == "F0" else 80
    language_model = instantiate_candidate(compile_candidate(candidate, width_override=width))
    language_model.context_length = CONTEXT_LENGTH
    return language_model if variant == "F0" else FactSlotFusionModel(language_model, variant="F1")


def _forward_loss(model: nn.Module, batch: dict[str, Any], variant: str) -> dict[str, Tensor]:
    if variant == "F0":
        logits = model(batch["input_ids"])
        shifted_logits = logits[:, :-1, :].contiguous()
        shifted_labels = batch["lm_labels"][:, 1:].contiguous()
        loss = F.cross_entropy(
            shifted_logits.reshape(-1, shifted_logits.shape[-1]),
            shifted_labels.reshape(-1), ignore_index=-100,
        )
        zero = loss.detach() * 0.0
        return {"loss": loss, "lm_loss": loss, "slot_loss": zero, "unknown_loss": zero}
    assert isinstance(model, FactSlotFusionModel)
    outputs = model(
        batch["input_ids"], query_keys=batch["query_keys"],
        fact_keys=batch["fact_keys"], value_token_ids=batch["value_token_ids"],
        answer_positions=batch["answer_positions"],
    )
    return model.compute_loss(
        outputs, batch["lm_labels"], batch["slot_targets"],
        batch["answerable_targets"], **LOSS_WEIGHTS,
    )


def _train_one(
    candidate: dict[str, Any], variant: str, seed: int,
    batches: list[list[RetrievalExample]], learning_rate: float,
    device: torch.device, output_dir: Path,
) -> dict[str, Any]:
    model = _candidate_model(candidate, variant, seed).to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    expected = 132848 if variant == "F0" else 126978
    if parameters != expected:
        raise AssertionError(f"{variant} parameter count {parameters} != expected {expected}")
    initial_sha = _state_sha256(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    sampler = hashlib.sha256()
    loss_hashes = {key: hashlib.sha256() for key in ("total", "lm", "slot", "unknown")}
    loss_values = {key: [] for key in loss_hashes}
    model.train()
    started = time.perf_counter()
    for step, examples in enumerate(batches):
        sampler.update(str(step).encode("ascii") + b"\0")
        for example in examples:
            sampler.update(example.sample_id.encode("utf-8") + b"\0")
        values = _forward_loss(model, _make_batch(examples, device), variant)
        loss = values["loss"]
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite {variant} loss at seed={seed}, step={step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        for key, source in (("total", "loss"), ("lm", "lm_loss"),
                            ("slot", "slot_loss"), ("unknown", "unknown_loss")):
            value = float(values[source].detach().cpu())
            loss_values[key].append(value)
            loss_hashes[key].update(struct.pack("<d", value))
    seconds = time.perf_counter() - started
    final_sha = _state_sha256(model)
    checkpoint = output_dir / f"{variant.lower()}_seed{seed}.pt"
    torch.save({
        "schema_version": "top30-fusion-checkpoint-v1", "variant": variant,
        "seed": seed, "parameter_count": parameters, "state_dict": model.state_dict(),
        "initial_state_sha256": initial_sha, "final_state_sha256": final_sha,
    }, checkpoint)
    sampler_sha = sampler.hexdigest()
    loss_shas = {key: value.hexdigest() for key, value in loss_hashes.items()}
    return {
        "variant": variant, "seed": seed, "parameter_count": parameters,
        "initial_state_sha256": initial_sha, "sampler_trace_sha256": sampler_sha,
        "loss_trace_sha256": loss_shas, "final_state_sha256": final_sha,
        "training_trace_sha256": hashlib.sha256(
            (initial_sha + sampler_sha + "".join(loss_shas.values()) + final_sha).encode("ascii")
        ).hexdigest(),
        "loss_means": {key: sum(values) / len(values) for key, values in loss_values.items()},
        "steps": len(batches), "batch_size": len(batches[0]), "learning_rate": learning_rate,
        "optimizer": "AdamW", "gradient_clip_norm": 1.0, "train_seconds": seconds,
        "checkpoint": str(checkpoint),
    }


def run_training(
    *, seeds: tuple[int, ...] = SEEDS, steps: int = 400, batch_size: int = 16,
    learning_rate: float = 1e-3, examples_per_fact_count: int = 24,
    device_name: str = "cpu",
    output_dir: str | Path = "artifacts/top30/fusion-training",
) -> dict[str, Any]:
    _configure_determinism()
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in SEEDS for seed in seeds):
        raise ValueError(f"seeds must be a unique non-empty subset of {SEEDS}")
    if min(steps, batch_size, examples_per_fact_count) < 1 or learning_rate <= 0:
        raise ValueError("steps, batch size, data size and learning rate must be positive")
    device = torch.device(device_name)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    candidate = next(item for item in generate_candidates() if item["candidate_id"] == "HIE-005")
    runs = []
    for seed in seeds:
        suite = build_suite(seed=seed, examples_per_fact_count=examples_per_fact_count)
        contract = validate_suite(suite)
        manifest = manifest_sha256(suite)
        train = suite["train"]
        sampler_rng = random.Random(seed + 91001)
        batches = [sampler_rng.choices(train, k=batch_size) for _ in range(steps)]
        paired_sample_sha = hashlib.sha256(json.dumps(
            [[row.sample_id for row in batch] for batch in batches],
            separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        candidate_runs = []
        for variant in ("F0", "F1"):
            result = _train_one(
                candidate, variant, seed, batches, learning_rate, device, destination
            )
            result.update({
                "manifest_sha256": manifest,
                "paired_sample_schedule_sha256": paired_sample_sha,
                "dataset_contract": contract,
            })
            candidate_runs.append(result)
        f1_lm = _candidate_model(candidate, "F1", seed)
        f2_model = FactSlotFusionModel(f1_lm.language_model, variant="F2").to(device)
        payload = torch.load(
            destination / f"f1_seed{seed}.pt", map_location=device, weights_only=True
        )
        f2_model.load_state_dict(payload["state_dict"], strict=True)
        f2_sha = _state_sha256(f2_model)
        if f2_sha != candidate_runs[1]["final_state_sha256"]:
            raise AssertionError("F2 checkpoint reuse changed the learned F1 state")
        runs.append({
            "seed": seed, "manifest_sha256": manifest,
            "paired_sample_schedule_sha256": paired_sample_sha,
            "candidates": candidate_runs,
            "f2_reuse": {
                "source_checkpoint": f"f1_seed{seed}.pt",
                "loaded_state_sha256": f2_sha,
                "matches_f1_final_state": True, "trained_separately": False,
            },
        })
    summary = {
        "schema_version": "top30-fusion-training-v1", "status": "COMPLETED",
        "candidate": "HIE-005", "seeds": list(seeds), "steps_per_seed": steps,
        "batch_size": batch_size, "learning_rate": learning_rate, "optimizer": "AdamW",
        "context_length": CONTEXT_LENGTH, "loss_weights": LOSS_WEIGHTS,
        "training_example_count_per_seed": len(build_suite(
            seed=seeds[0], examples_per_fact_count=examples_per_fact_count
        )["train"]),
        "runs": runs,
    }
    summary_path = destination / "fusion-training-summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--examples-per-fact-count", type=int, default=24)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/top30/fusion-training"))
    args = parser.parse_args()
    result = run_training(
        seeds=tuple(args.seeds), steps=args.steps, batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        examples_per_fact_count=args.examples_per_fact_count,
        device_name=args.device, output_dir=args.output_dir,
    )
    print(json.dumps({
        "status": result["status"], "seeds": result["seeds"],
        "summary_path": result["summary_path"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
