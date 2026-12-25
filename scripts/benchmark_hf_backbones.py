"""Common local smoke benchmark for selected Hugging Face causal-LM backbones.

This is an engineering smoke test, not an AGI capability benchmark.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any

MODELS = {
    "gpt-x3": "AxiomicLabs/GPT-X3-150M",
    "mamba3-siso": "state-spaces/mamba3-siso-187m",
    "mamba3-mimo": "state-spaces/mamba3-mimo-187m",
    "rwkv7": "RWKV/RWKV7-1.5B-20260805",
    "falcon-h1": "tiiuae/Falcon-H1-0.5B-Base",
    "pythia": "EleutherAI/pythia-160m",
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M",
    "smollm2-135m-intermediate": "HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints",
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B",
}

PROMPTS = [
    "A useful scientific experiment has three parts:",
    "If a system is in state A, action X changes it to state B. The next state is",
    "Explain the difference between correlation and causation in one paragraph:",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--tokenizer", default=None,
                        help="Override tokenizer repo; useful for Mamba-3.")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or a torch device string.")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"],
                        default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", default=None)
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Enable remote model code for repositories that require it.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from transformers import AutoTokenizer

    model_id = MODELS[args.model]
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")

    if args.dtype == "auto":
        dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else (
            torch.float16 if device.startswith("cuda") else torch.float32
        )
    else:
        dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[args.dtype]

    tokenizer_id = args.tokenizer or model_id
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_id, revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    load_started = time.perf_counter()
    if args.model.startswith("mamba3-"):
        try:
            from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
        except ImportError as exc:
            raise RuntimeError(
                "Mamba-3 needs the official mamba_ssm package and a compatible CUDA build."
            ) from exc
        model = MambaLMHeadModel.from_pretrained(
            model_id, device=device, dtype=dtype
        )
    else:
        from transformers import AutoModelForCausalLM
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

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    samples: list[dict[str, Any]] = []
    for prompt in PROMPTS:
        encoded = tokenizer(prompt, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        durations: list[float] = []
        generated_text = ""
        generated_tokens = 0
        for _ in range(max(1, args.repeats)):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            durations.append(time.perf_counter() - started)
            new_ids = output[0, encoded["input_ids"].shape[1]:]
            generated_tokens = int(new_ids.numel())
            generated_text = tokenizer.decode(new_ids, skip_special_tokens=True)
        median_seconds = statistics.median(durations)
        samples.append({
            "prompt": prompt,
            "prompt_tokens": int(encoded["input_ids"].shape[-1]),
            "generated_tokens": generated_tokens,
            "median_generation_seconds": median_seconds,
            "generated_tokens_per_second": (
                generated_tokens / median_seconds if median_seconds > 0 else None
            ),
            "completion": generated_text,
        })

    peak_vram = None
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        peak_vram = int(torch.cuda.max_memory_allocated())

    result = {
        "model_id": model_id,
        "revision": resolved_revision,
        "requested_revision": args.revision,
        "tokenizer_revision": tokenizer_revision,
        "model_parameter_count": model_parameter_count,
        "model_family": args.model,
        "tokenizer_id": tokenizer_id,
        "device": device,
        "dtype": str(dtype),
        "load_seconds": load_seconds,
        "peak_cuda_memory_bytes": peak_vram,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "max_new_tokens": args.max_new_tokens,
        "repeats": args.repeats,
        "samples": samples,
        "scope_note": "Smoke benchmark only; not evidence of AGI or cognitive capability.",
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
