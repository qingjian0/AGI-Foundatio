"""Score task-valid UAGI-025 candidates with frozen causal-LM likelihoods."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.evaluate_hf_uagi025 import load_partition
from scripts.uagi025_candidates import candidate_set
from scripts.uagi025_candidate_scoring import rank_candidates, score_candidate_nlls


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--tokenizer-revision", default=None)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test", "ood"), default="test")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("results/uagi025-hf-candidate-ranking"))
    return parser.parse_args()


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(args.dtype)
    if dtype is None:
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else (
            torch.float16 if device == "cuda" else torch.float32
        )

    rows, manifest = load_partition(args.data_dir, args.split)
    tokenizer_id = args.tokenizer or args.model
    tokenizer_revision = args.tokenizer_revision or args.revision
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_id,
        revision=tokenizer_revision,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token

    load_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        device_map="auto" if device == "cuda" else None,
    )
    if device == "cpu":
        model.to(device)
    model.eval()
    load_seconds = time.perf_counter() - load_started
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    resolved_revision = getattr(model.config, "_commit_hash", None) or args.revision
    resolved_tokenizer_revision = tokenizer.init_kwargs.get("_commit_hash") or tokenizer_revision
    input_device = next(model.parameters()).device

    args.output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    predictions_path = args.output_dir / f"{safe_name}-{args.split}-ranking.jsonl"
    totals: dict[str, dict[str, float]] = defaultdict(
        lambda: {"correct": 0, "total": 0, "gold_rank_sum": 0, "candidate_count_sum": 0}
    )
    all_records = []
    started = time.perf_counter()
    with predictions_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            candidates, valid_answers = candidate_set(row)
            nlls = score_candidate_nlls(
                model, tokenizer, row["prompt"], candidates, input_device
            )
            ranking = rank_candidates(candidates, nlls, valid_answers)
            task = row["task"]
            task_total = totals[task]
            task_total["correct"] += int(ranking["ranking_correct"])
            task_total["total"] += 1
            task_total["gold_rank_sum"] += ranking["best_valid_rank"]
            task_total["candidate_count_sum"] += len(candidates)
            record = {
                "example_id": row["example_id"],
                "split": args.split,
                "task": task,
                "target": row["target"],
                "valid_answers": sorted(valid_answers),
                "candidates": candidates,
                "candidate_mean_nll": nlls,
                **ranking,
                "metadata": row.get("metadata", {}),
            }
            all_records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    per_task = {
        task: {
            "correct": int(values["correct"]),
            "total": int(values["total"]),
            "candidate_ranking_accuracy": values["correct"] / values["total"],
            "mean_best_valid_rank": values["gold_rank_sum"] / values["total"],
            "mean_candidate_count": values["candidate_count_sum"] / values["total"],
        }
        for task, values in sorted(totals.items())
    }
    count = len(rows)
    correct = sum(values["correct"] for values in totals.values())
    summary = {
        "track": "frozen_zero_shot_candidate_likelihood",
        "model_id": args.model,
        "model_revision": resolved_revision,
        "tokenizer_id": tokenizer_id,
        "tokenizer_revision": resolved_tokenizer_revision,
        "model_parameter_count": parameter_count,
        "dataset_generator_version": manifest["generator_version"],
        "dataset_seed": manifest["seed"],
        "dataset_split": args.split,
        "dataset_split_sha256": manifest["splits"][args.split]["sha256"],
        "dataset_manifest_sha256": hashlib.sha256(
            (args.data_dir / "manifest.json").read_bytes()
        ).hexdigest(),
        "device": device,
        "dtype": str(dtype),
        "example_count": count,
        "candidate_ranking_accuracy": correct / count if count else 0.0,
        "mean_best_valid_rank": (
            sum(values["gold_rank_sum"] for values in totals.values()) / count if count else 0.0
        ),
        "per_task": per_task,
        "load_seconds": load_seconds,
        "evaluation_seconds": time.perf_counter() - started,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "predictions_jsonl": str(predictions_path),
        "scope_note": (
            "Frozen zero-shot candidate likelihood on deterministic synthetic tasks; "
            "separate from free generation and not evidence of AGI."
        ),
    }
    summary_path = args.output_dir / f"{safe_name}-{args.split}-ranking-summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
