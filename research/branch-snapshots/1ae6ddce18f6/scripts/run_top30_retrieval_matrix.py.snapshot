"""Train and evaluate one Top-30 candidate on the shared retrieval matrix."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from agi_ai.architecture_modules import instantiate_candidate
from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates
from scripts.generate_architecture_candidates_v2 import generate_candidates_v2
from scripts.run_g1_candidate import (
    _set_training_retrieval_index,
    batch_loss,
    evaluate,
)
from scripts.top30_retrieval_dataset_v1 import build_suite, manifest_sha256, validate_suite


SEEDS = (17, 29, 43)
COMMON_CONTEXT_LENGTH = 512


def _catalog(catalog: str) -> list[dict[str, Any]]:
    if catalog == "v1":
        return compile_portfolio(generate_candidates())
    if catalog == "v2":
        return compile_portfolio(generate_candidates_v2())
    raise ValueError("catalog must be v1 or v2")


def _run_seed(
    item: dict[str, Any],
    seed: int,
    steps: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    suite = build_suite(seed=seed, examples_per_fact_count=4)
    contract = validate_suite(
        suite,
        # These lists are represented by the exact split-level keys in the validated data.
        fact_keys=sorted({
            key for row in suite["assignment_ood"]
            for key, _ in __import__("scripts.top30_retrieval_dataset_v1", fromlist=["parse_prompt"]).parse_prompt(row.prompt)[0]
        }),
        train_absent_keys=sorted({
            __import__("scripts.top30_retrieval_dataset_v1", fromlist=["parse_prompt"]).parse_prompt(row.prompt)[1]
            for row in suite["train"] if row.metadata["answerable"] == "false"
        }),
        heldout_absent_keys=sorted({
            __import__("scripts.top30_retrieval_dataset_v1", fromlist=["parse_prompt"]).parse_prompt(row.prompt)[1]
            for row in suite["unknown_ood"]
        }),
    )
    data_sha = manifest_sha256(suite)
    train = suite["train"]
    max_prompt_bytes = max(len(row.prompt.encode("utf-8")) for rows in suite.values() for row in rows)
    if max_prompt_bytes > COMMON_CONTEXT_LENGTH:
        raise ValueError(
            f"dataset prompt length {max_prompt_bytes} exceeds common context {COMMON_CONTEXT_LENGTH}"
        )

    model = instantiate_candidate(item).to(device)
    native_context_length = int(model.context_length)
    # Context is controlled across candidates; native profile remains recorded as metadata.
    model.context_length = COMMON_CONTEXT_LENGTH
    _set_training_retrieval_index(model, item, train, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    losses: list[float] = []
    processed_tokens = 0
    started = time.perf_counter()
    model.train()
    for step in range(steps):
        batch = random.choices(train, k=batch_size)
        loss, token_count = batch_loss(model, batch, device)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss for {item['candidate_id']} seed {seed} step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        processed_tokens += token_count
    train_seconds = time.perf_counter() - started

    model.eval()
    train_metrics, _, _ = evaluate(model, train, device, max_new_bytes=16)
    eval_metrics: dict[str, Any] = {}
    for split in ("assignment_ood", "key_ood", "format_ood", "unknown_ood"):
        metrics, _, elapsed = evaluate(model, suite[split], device, max_new_bytes=16)
        eval_metrics[split] = {
            **metrics,
            "evaluation_seconds": elapsed,
        }

    parameter_count = model.trainable_parameter_count()
    result = {
        "seed": seed,
        "candidate_id": item["candidate_id"],
        "family": item["family"],
        "dataset_sha256": data_sha,
        "dataset_contract": contract,
        "protocol": {
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "optimizer": "AdamW",
            "gradient_clip_norm": 1.0,
            "context_length_common": COMMON_CONTEXT_LENGTH,
            "context_length_native_profile": native_context_length,
            "fact_counts": [4, 8, 12, 16, 24, 32],
            "examples_per_fact_count": 4,
            "train_examples_including_unknown": len(train),
            "ood_examples_per_split": {
                split: len(suite[split])
                for split in ("assignment_ood", "key_ood", "format_ood", "unknown_ood")
            },
            "target_format": "P{fact_index_hex}V{raw_utf8_value}; UNKNOWN for absent key",
        },
        "parameters": {
            "actual_trainable": parameter_count,
            "compiler_formula": int(item["compiled_graph"]["parameter_count"]),
            "compiler_delta": parameter_count - int(item["compiled_graph"]["parameter_count"]),
            "runtime_memory_slots": int(item["compiled_graph"]["runtime_state"].get("external_memory_slots", 0)),
        },
        "train": train_metrics,
        "evaluation": eval_metrics,
        "optimization": {
            "first_loss": losses[0],
            "final_loss": losses[-1],
            "mean_last_50_loss": statistics.fmean(losses[-50:]),
            "train_seconds": train_seconds,
            "processed_input_tokens": processed_tokens,
            "input_tokens_per_second": processed_tokens / train_seconds if train_seconds else 0.0,
        },
        "warning": (
            "Synthetic autoregressive retrieval diagnostic. Exact match measures this task "
            "contract only; it is not a general language or AGI capability score."
        ),
    }
    del model, optimizer
    return result


def run_candidate(
    candidate_id: str,
    catalog: str,
    seeds: tuple[int, ...] = SEEDS,
    steps: int = 400,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    device_name: str = "cpu",
) -> dict[str, Any]:
    if not candidate_id:
        raise ValueError("candidate_id is required")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in SEEDS for seed in seeds):
        raise ValueError(f"seeds must be a unique non-empty subset of {SEEDS}")
    if min(steps, batch_size) < 1 or learning_rate <= 0:
        raise ValueError("steps, batch_size, and learning_rate must be positive")
    candidates = _catalog(catalog)
    item = next((row for row in candidates if row["candidate_id"] == candidate_id), None)
    if item is None:
        raise ValueError(f"candidate {candidate_id} not found in catalog {catalog}")
    device = torch.device(device_name)
    runs = [
        _run_seed(item, seed, steps, batch_size, learning_rate, device)
        for seed in seeds
    ]
    metrics = ("exact_match",)
    aggregate: dict[str, Any] = {}
    for split in ("assignment_ood", "key_ood", "format_ood", "unknown_ood"):
        values = [float(run["evaluation"][split]["exact_match"]) for run in runs]
        aggregate[split] = {
            "mean_exact_match": statistics.fmean(values),
            "sd_exact_match": statistics.pstdev(values) if len(values) > 1 else 0.0,
            "per_seed": values,
        }
    return {
        "schema_version": "top30-retrieval-matrix-v1",
        "candidate_id": candidate_id,
        "catalog": catalog,
        "family": item["family"],
        "parameter_target": int(item["parameter_target"]),
        "compiled_parameter_count": int(item["compiled_graph"]["parameter_count"]),
        "actual_parameter_count": int(runs[0]["parameters"]["actual_trainable"]),
        "seeds": list(seeds),
        "steps_per_seed": steps,
        "aggregate": aggregate,
        "runs": runs,
        "status": "COMPLETED",
        "warning": (
            "The benchmark is a synthetic retrieval screen; scores rank candidates only "
            "within this protocol and must be followed by planning and natural-language validation."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--catalog", choices=("v1", "v2"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_candidate(
        candidate_id=args.candidate_id,
        catalog=args.catalog,
        seeds=tuple(args.seeds),
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device_name=args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidate_id": result["candidate_id"],
        "aggregate": result["aggregate"],
        "output": str(args.output),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
