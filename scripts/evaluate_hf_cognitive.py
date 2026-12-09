"""Evaluate a Hugging Face causal LM on AGI-Foundatio's synthetic cognitive suite.

Outputs per-example JSONL and aggregate exact-match metrics. This is a narrow
benchmark adapter, not a general intelligence evaluation.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agi_ai.benchmark import build_suite
from scripts.benchmark_hf_backbones import MODELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(key for key in MODELS if not key.startswith("mamba3-")), required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--examples-per-task", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("results/hf-cognitive"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(args.dtype)
    if dtype is None:
        dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else (
            torch.float16 if device.startswith("cuda") else torch.float32
        )

    model_id = MODELS[args.model]
    tokenizer_id = args.tokenizer or model_id
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_id, revision=args.revision, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=args.revision,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code or args.model == "gpt-x3",
        device_map="auto" if device.startswith("cuda") else None,
    )
    if not device.startswith("cuda"):
        model.to(device)
    model.eval()
    load_seconds = time.perf_counter() - load_started
    model_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    resolved_revision = (
        getattr(getattr(model, "config", None), "_commit_hash", None)
        or tokenizer.init_kwargs.get("_commit_hash")
        or args.revision
    )
    tokenizer_revision = tokenizer.init_kwargs.get("_commit_hash") or args.revision

    train, ood = build_suite(args.seed, args.examples_per_task)
    examples = [("train", item) for item in train] + [("ood", item) for item in ood]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / f"{args.model}-seed-{args.seed}.jsonl"
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    started = time.perf_counter()

    with predictions_path.open("w", encoding="utf-8") as stream:
        for split, example in examples:
            encoded = tokenizer(example.prompt, return_tensors="pt")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            new_tokens = output[0, encoded["input_ids"].shape[1]:]
            prediction = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            correct = int(prediction == example.target)
            key = f"{split}/{example.task}"
            totals[key][0] += correct
            totals[key][1] += 1
            record: dict[str, Any] = {
                "split": split,
                "task": example.task,
                "prompt": example.prompt,
                "target": example.target,
                "prediction": prediction,
                "exact_match": bool(correct),
                "metadata": example.metadata,
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    metrics = {
        key: {"correct": values[0], "total": values[1], "exact_match": values[0] / values[1]}
        for key, values in sorted(totals.items())
    }
    summary = {
        "model_id": model_id,
        "revision": resolved_revision,
        "requested_revision": args.revision,
        "tokenizer_revision": tokenizer_revision,
        "model_parameter_count": model_parameter_count,
        "tokenizer_id": tokenizer_id,
        "device": device,
        "dtype": str(dtype),
        "seed": args.seed,
        "examples_per_task": args.examples_per_task,
        "max_new_tokens": args.max_new_tokens,
        "load_seconds": load_seconds,
        "evaluation_seconds": time.perf_counter() - started,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "metrics": metrics,
        "predictions_jsonl": str(predictions_path),
        "scope_note": "Synthetic narrow-task evaluation; not evidence of AGI.",
    }
    summary_path = args.output_dir / f"{args.model}-seed-{args.seed}-summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
