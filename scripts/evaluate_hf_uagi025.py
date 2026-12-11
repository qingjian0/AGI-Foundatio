"""Evaluate a Hugging Face causal LM on the exact UAGI-025 v2 JSONL partitions.

This is a frozen zero-shot adapter. It does not train or adapt the model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import time
from pathlib import Path
from typing import Any

GENERATOR_VERSION = "uagi-025-dataset-v2"
VALID_SPLITS = {"dev", "test", "ood"}


def configure_generation_tokenizer(tokenizer: Any) -> bool:
    """Ensure generation has a valid pad ID; return whether a token was added."""
    if tokenizer.pad_token_id is not None:
        return False
    if tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
        return False
    if tokenizer.unk_token_id is not None:
        tokenizer.pad_token = tokenizer.unk_token
        return False
    return bool(tokenizer.add_special_tokens({"pad_token": "<|uagi_pad|>"}))


def prepare_generation_inputs(encoded: dict[str, Any]) -> dict[str, Any]:
    """Drop optional segment IDs; causal-LM generation does not require them."""
    return {key: value for key, value in encoded.items() if key != "token_type_ids"}


def normalize_answer(value: str) -> str:
    """Normalize only casing and whitespace; preserve symbols and values."""
    return re.sub(r"\s+", " ", value).strip().casefold()


def load_partition(data_dir: Path, split: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}")
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("generator_version") != GENERATOR_VERSION:
        raise ValueError(
            f"expected {GENERATOR_VERSION}, got {manifest.get('generator_version')!r}"
        )
    split_info = manifest.get("splits", {}).get(split)
    if not isinstance(split_info, dict):
        raise TypeError(f"manifest has no metadata for split {split!r}")
    path = data_dir / str(split_info["file"])
    payload = path.read_bytes()
    actual_hash = hashlib.sha256(payload).hexdigest()
    if actual_hash != split_info.get("sha256"):
        raise ValueError(f"{split} partition SHA-256 mismatch")
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line]
    if len(rows) != split_info.get("count"):
        raise ValueError(f"{split} partition count mismatch")
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"partition contains row with split={row.get('split')!r}")
        if not row.get("prompt", "").endswith("<ANSWER>"):
            raise ValueError("all prompts must end with <ANSWER>")
        if not row.get("target"):
            raise ValueError("all targets must be non-empty")
    return rows, manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face model repository ID")
    parser.add_argument("--revision", required=True, help="Immutable model commit SHA")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--tokenizer-revision", default=None)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=sorted(VALID_SPLITS), default="test")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("results/uagi025-hf-zero-shot"))
    return parser.parse_args()


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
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
        tokenizer_id, revision=tokenizer_revision,
        trust_remote_code=args.trust_remote_code,
    )
    added_pad_token = configure_generation_tokenizer(tokenizer)

    load_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        device_map="auto" if device == "cuda" else None,
    )
    if added_pad_token:
        model.resize_token_embeddings(len(tokenizer))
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
    predictions_path = args.output_dir / f"{safe_name}-{args.split}.jsonl"
    task_totals: dict[str, dict[str, int]] = {}
    raw_records = []
    input_lengths: list[int] = []
    generated_lengths: list[int] = []
    sample_latencies: list[float] = []
    started = time.perf_counter()
    with predictions_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            encoded = tokenizer(row["prompt"], return_tensors="pt")
            encoded = prepare_generation_inputs(encoded)
            encoded = {key: value.to(input_device) for key, value in encoded.items()}
            input_length = int(encoded["input_ids"].shape[1])
            context_limit = getattr(model.config, "max_position_embeddings", None) or getattr(model.config, "n_positions", None)
            if context_limit and input_length + args.max_new_tokens > context_limit:
                raise ValueError(
                    f"prompt plus generation budget ({input_length + args.max_new_tokens}) "
                    f"exceeds model context limit ({context_limit}) for {row['example_id']}"
                )
            sample_started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            sample_latency = time.perf_counter() - sample_started
            generated = output[0, input_length:]
            generated_length = int(generated.shape[0])
            input_lengths.append(input_length)
            generated_lengths.append(generated_length)
            sample_latencies.append(sample_latency)
            raw_generation = tokenizer.decode(generated, skip_special_tokens=False)
            prediction = tokenizer.decode(generated, skip_special_tokens=True).strip()
            target = row["target"]
            strict = int(prediction == target)
            normalized = int(normalize_answer(prediction) == normalize_answer(target))
            task = row["task"]
            totals = task_totals.setdefault(task, {"strict_correct": 0, "normalized_correct": 0, "total": 0})
            totals["strict_correct"] += strict
            totals["normalized_correct"] += normalized
            totals["total"] += 1
            record = {
                "example_id": row["example_id"],
                "split": args.split,
                "task": task,
                "prompt": row["prompt"],
                "target": target,
                "raw_generation": raw_generation,
                "prediction": prediction,
                "strict_exact_match": bool(strict),
                "normalized_exact_match": bool(normalized),
                "input_tokens": input_length,
                "generated_tokens": generated_length,
                "latency_seconds": sample_latency,
                "metadata": row.get("metadata", {}),
            }
            raw_records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    per_task = {
        task: {
            **values,
            "strict_exact_match": values["strict_correct"] / values["total"],
            "normalized_exact_match": values["normalized_correct"] / values["total"],
        }
        for task, values in sorted(task_totals.items())
    }
    count = len(rows)
    summary = {
        "track": "frozen_zero_shot_base",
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
        "max_new_tokens": args.max_new_tokens,
        "example_count": count,
        "context_limit_tokens": getattr(model.config, "max_position_embeddings", None) or getattr(model.config, "n_positions", None),
        "input_tokens_total": sum(input_lengths),
        "input_tokens_mean": sum(input_lengths) / count if count else 0.0,
        "input_tokens_max": max(input_lengths, default=0),
        "generated_tokens_total": sum(generated_lengths),
        "generated_tokens_mean": sum(generated_lengths) / count if count else 0.0,
        "generated_tokens_per_second": sum(generated_lengths) / max(time.perf_counter() - started, 1e-9),
        "mean_sample_latency_seconds": sum(sample_latencies) / count if count else 0.0,
        "max_sample_latency_seconds": max(sample_latencies, default=0.0),
        "preview_examples": [
            {
                "example_id": record["example_id"],
                "task": record["task"],
                "target": record["target"],
                "prediction": record["prediction"],
                "raw_generation": record["raw_generation"][:240],
                "strict_exact_match": record["strict_exact_match"],
            }
            for record in raw_records[:12]
        ],
        "strict_exact_match": sum(x["strict_correct"] for x in task_totals.values()) / count if count else 0.0,
        "normalized_exact_match": sum(x["normalized_correct"] for x in task_totals.values()) / count if count else 0.0,
        "per_task": per_task,
        "load_seconds": load_seconds,
        "evaluation_seconds": time.perf_counter() - started,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "predictions_jsonl": str(predictions_path),
        "scope_note": "Frozen zero-shot narrow synthetic benchmark; not evidence of AGI.",
    }
    summary_path = args.output_dir / f"{safe_name}-{args.split}-summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
