"""Evaluate one native checkpoint on cognitive and long-context byte tasks.

Scores are capability diagnostics for the declared synthetic suite, not AGI evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from agi_ai.benchmark import TaskExample, build_suite

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FAMILY_MANIFEST = (
    ROOT / "experiments/architecture-search/agi-100m-matched-family-reference-v1.json"
)
DEFAULT_ANC_MANIFEST = (
    ROOT / "experiments/architecture-search/agi-100m-anc-omega-reference-v1.json"
)
DEFAULT_CANDIDATES = {
    "transformer": "A100-TRF-001",
    "state_space": "A100-SSM-001",
    "rwkv": "A100-RWKV-001",
    "linear_attention": "A100-LIN-001",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _read_state_dict(path: Path, device: torch.device) -> dict[str, Tensor]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must contain a state dictionary")
    for key in ("model_state_dict", "model", "state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, dict) and value and all(
            isinstance(name, str) for name in value
        ):
            return value
    if checkpoint and all(
        isinstance(name, str) and isinstance(value, Tensor)
        for name, value in checkpoint.items()
    ):
        return checkpoint
    raise ValueError(
        "checkpoint must contain model_state_dict, model, state_dict, or a raw state dict"
    )


def _build_model(
    model_name: str,
    candidate_id: str | None,
    manifest_path: Path,
    memory_capacity: int,
    anc_manifest_path: Path = DEFAULT_ANC_MANIFEST,
) -> tuple[nn.Module, str, int | None, int | None]:
    candidate: dict[str, Any] | None = None
    max_context: int | None = None
    training_context: int | None = None
    if model_name == "foundation-a":
        from agi_ai.foundation import FoundationModel

        model: nn.Module = FoundationModel()
        model_id = model_name
    elif model_name == "foundation-b":
        from agi_ai.foundation_memory import FoundationMemoryModel

        model = FoundationMemoryModel(memory_capacity=memory_capacity)
        model_id = f"{model_name}-memory-{memory_capacity}"
    elif model_name == "anc_omega":
        from scripts import train_agi_100m_linear_attention as trainer

        anc_manifest, candidate = trainer.load_model_candidate(anc_manifest_path)
        model = trainer.build_training_model(
            candidate, activation_checkpoint_chunk_size=64,
        )
        model_id = str(anc_manifest.get("source_candidate", "anc_omega"))
        training_context = int(anc_manifest["architecture"]["context_length"])
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        candidates = manifest.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError("family manifest must contain a candidates list")
        wanted = candidate_id or DEFAULT_CANDIDATES.get(model_name)
        matches = [
            item for item in candidates
            if item.get("candidate_id") == wanted and item.get("family") == model_name
        ]
        if len(matches) != 1:
            raise ValueError(
                f"expected one {model_name} candidate {wanted!r} in {manifest_path}"
            )
        candidate = matches[0]
        if model_name == "transformer":
            from agi_ai.transformer_family import TransformerFamilyModel

            model = TransformerFamilyModel(candidate)
        elif model_name == "state_space":
            from agi_ai.ssm_family import DiagonalSSMFamilyModel

            model = DiagonalSSMFamilyModel(
                candidate, activation_checkpoint_chunk_size=None
            )
        elif model_name == "rwkv":
            from agi_ai.rwkv_family import RWKVFamilyModel

            model = RWKVFamilyModel(candidate, activation_checkpoint_chunk_size=None)
        elif model_name == "linear_attention":
            from agi_ai.linear_attention_family import LinearAttentionFamilyModel

            model = LinearAttentionFamilyModel(
                candidate, activation_checkpoint_chunk_size=64
            )
        else:
            raise ValueError(f"unsupported model family: {model_name}")
        model_id = str(candidate["candidate_id"])
        factor_context = candidate.get("factors", {}).get("context")
        if factor_context is not None:
            training_context = int(factor_context)
            if model_name == "transformer":
                max_context = training_context
    if max_context is None and model_name != "anc_omega":
        value = getattr(model, "context_length", None)
        if value is not None:
            max_context = int(value)
    return model, model_id, max_context, training_context


def _extract_logits(model: nn.Module, input_ids: Tensor) -> Tensor:
    result = model(input_ids)
    logits = result[0] if isinstance(result, (tuple, list)) else result
    if not isinstance(logits, Tensor) or logits.ndim != 3 or logits.shape[-1] != 256:
        raise TypeError("model must return byte logits with shape [batch, sequence, 256]")
    return logits


def _score_example(
    model: nn.Module,
    example: TaskExample,
    device: torch.device,
) -> dict[str, float | int | bool]:
    prompt = list(example.prompt.encode("utf-8"))
    target = list((example.target + "\n").encode("utf-8"))
    if not prompt or not target:
        raise ValueError("prompt and target must be non-empty")
    input_ids = torch.tensor([prompt + target[:-1]], dtype=torch.long, device=device)
    logits = _extract_logits(model, input_ids)[0]
    target_logits = logits[len(prompt) - 1 : len(prompt) + len(target) - 1].float()
    targets = torch.tensor(target, dtype=torch.long, device=device)
    if target_logits.shape[0] != targets.shape[0]:
        raise ValueError("model output is too short for target scoring")
    predictions = target_logits.argmax(dim=-1)
    probabilities = torch.softmax(target_logits, dim=-1)
    token_correct = predictions.eq(targets)
    target_probabilities = probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
    brier = probabilities.square().sum(dim=-1) - 2.0 * target_probabilities + 1.0
    confidence = probabilities.max(dim=-1).values
    nll = nn.functional.cross_entropy(target_logits, targets, reduction="sum")
    return {
        "exact_match": bool(token_correct.all().item()),
        "token_correct": int(token_correct.sum().item()),
        "token_count": len(target),
        "nll_sum": float(nll.item()),
        "brier_sum": float(brier.sum().item()),
        "confidence_sum": float(confidence.sum().item()),
        "confidence_correct": [
            [float(conf), int(correct)]
            for conf, correct in zip(
                confidence.detach().cpu().tolist(),
                token_correct.detach().cpu().tolist(),
                strict=True,
            )
        ],
    }


def _ece(rows: list[list[float | int]], bins: int = 10) -> float:
    if not rows:
        return 0.0
    total = len(rows)
    error = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        selected = [
            (float(confidence), int(correct))
            for confidence, correct in rows
            if lower <= float(confidence) < upper
            or (index == bins - 1 and float(confidence) == 1.0)
        ]
        if selected:
            mean_confidence = sum(item[0] for item in selected) / len(selected)
            mean_accuracy = sum(item[1] for item in selected) / len(selected)
            error += len(selected) / total * abs(mean_confidence - mean_accuracy)
    return error


def _aggregate(examples: list[TaskExample], scores: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[tuple[TaskExample, dict[str, Any]]]] = defaultdict(list)
    for example, score in zip(examples, scores, strict=True):
        groups[example.task].append((example, score))
    result: dict[str, Any] = {}
    for task, rows in sorted(groups.items()):
        token_count = sum(int(score["token_count"]) for _, score in rows)
        exact = sum(int(bool(score["exact_match"])) for _, score in rows)
        token_correct = sum(int(score["token_correct"]) for _, score in rows)
        nll = sum(float(score["nll_sum"]) for _, score in rows)
        brier = sum(float(score["brier_sum"]) for _, score in rows)
        confidence_correct = [
            pair for _, score in rows for pair in score["confidence_correct"]
        ]
        result[task] = {
            "examples": len(rows),
            "sequence_exact_match": exact / len(rows),
            "token_accuracy": token_correct / token_count,
            "mean_nll_per_byte": nll / token_count,
            "mean_multiclass_brier_per_byte": brier / token_count,
            "token_ece_10_bins": _ece(confidence_correct),
            "conditioning_bytes_mean": sum(
                len(example.prompt.encode("utf-8")) for example, _ in rows
            ) / len(rows),
        }
    return result


def _digest_examples(examples: list[TaskExample]) -> str:
    records = [
        {
            "task": item.task,
            "split": item.split,
            "prompt": item.prompt,
            "target": item.target,
            "metadata": item.metadata,
        }
        for item in examples
    ]
    payload = json.dumps(
        records, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _noise(length: int) -> str:
    chunks: list[str] = []
    index = 0
    total = 0
    while total < length:
        chunk = f"D{index:08d}=N{index:08d};"
        chunks.append(chunk)
        total += len(chunk)
        index += 1
    return "".join(chunks)[:length]


def _long_context_examples(
    seed: int,
    repetitions: int,
    context_length: int,
    position: float,
) -> list[TaskExample]:
    if not 0.0 <= position <= 1.0:
        raise ValueError("evidence position must be between zero and one")
    rng = random.Random(seed)
    examples: list[TaskExample] = []
    for index in range(repetitions):
        key = f"KEY{index:08d}"
        value = f"VAL{rng.randrange(10**8):08d}"
        target = value
        target_bytes = len((target + "\n").encode("utf-8"))
        prompt_length = context_length - target_bytes + 1
        prefix = "<FACTS> "
        suffix = f" <QUERY> retrieve {key} <ANSWER>"
        body_length = prompt_length - len(prefix) - len(suffix)
        fact = f"{key}={value};"
        filler_length = body_length - len(fact)
        if filler_length < 0:
            raise ValueError("context length is too short for the long-context prompt")
        filler = _noise(filler_length)
        insertion = int(filler_length * position)
        body = filler[:insertion] + fact + filler[insertion:]
        prompt = prefix + body + suffix
        prompt_bytes = len(prompt.encode("utf-8"))
        if prompt_bytes + target_bytes - 1 != context_length:
            raise RuntimeError("long-context prompt does not match requested byte length")
        examples.append(
            TaskExample(
                task="long_context_retrieval",
                split=f"context_{context_length}_position_{position:.2f}",
                prompt=prompt,
                target=target,
                metadata={
                    "context_length_bytes": str(context_length),
                    "evidence_position_fraction": f"{position:.4f}",
                    "evidence_offset_bytes": str(len(prefix) + insertion),
                },
            )
        )
    return examples


def _parse_ints(value: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated positive integers") from error
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def _parse_positions(value: str) -> list[float]:
    try:
        values = [float(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated values from 0 to 1") from error
    if not values or any(item < 0.0 or item > 1.0 for item in values):
        raise argparse.ArgumentTypeError("evidence positions must be between 0 and 1")
    return values


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        check=False,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "foundation-a", "foundation-b", "transformer",
            "state_space", "rwkv", "linear_attention", "anc_omega",
        ),
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-provenance", default=None)
    parser.add_argument("--candidate-id", default=None)
    parser.add_argument("--family-manifest", type=Path, default=DEFAULT_FAMILY_MANIFEST)
    parser.add_argument("--anc-model-manifest", type=Path, default=DEFAULT_ANC_MANIFEST)
    parser.add_argument("--memory-capacity", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--examples-per-task", type=int, default=16)
    parser.add_argument("--context-lengths", type=_parse_ints, default=[256, 512, 1024, 2048, 4096, 8192])
    parser.add_argument("--evidence-positions", type=_parse_positions, default=[0.05, 0.5, 0.95])
    parser.add_argument("--long-context-repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("native-capability-report.json"))
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")
    if args.threads < 1 or args.examples_per_task < 1 or args.long_context_repetitions < 1:
        raise ValueError("threads and example counts must be positive")
    if args.memory_capacity < 1:
        raise ValueError("memory capacity must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )
    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, model_id, max_context, training_context = _build_model(
        args.model, args.candidate_id, args.family_manifest, args.memory_capacity,
        args.anc_model_manifest,
    )
    state_dict = _read_state_dict(args.checkpoint, device)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    in_distribution, heldout = build_suite(args.seed, args.examples_per_task)

    with torch.inference_mode():
        in_scores = [_score_example(model, item, device) for item in in_distribution]
        heldout_scores = [_score_example(model, item, device) for item in heldout]
        context_results: dict[str, Any] = {}
        for context_length in args.context_lengths:
            context_key = str(context_length)
            if max_context is not None and context_length > max_context:
                context_results[context_key] = {
                    "status": "unsupported",
                    "model_context_limit_bytes": max_context,
                }
                continue
            position_results: dict[str, Any] = {}
            for position_index, position in enumerate(args.evidence_positions):
                examples = _long_context_examples(
                    args.seed + context_length + position_index,
                    args.long_context_repetitions,
                    context_length,
                    position,
                )
                scores = [_score_example(model, item, device) for item in examples]
                position_results[f"{position:.2f}"] = _aggregate(examples, scores)[
                    "long_context_retrieval"
                ]
            context_results[context_key] = {
                "status": "measured",
                "conditioning_window_bytes": context_length,
                "training_context_bytes": training_context,
                "length_status": (
                    "training_context_unknown"
                    if training_context is None
                    else (
                        "length_extrapolation"
                        if context_length > training_context
                        else "within_training_context"
                    )
                ),
                "evidence_positions": position_results,
            }

    report = {
        "schema_version": "single-native-model-capability-report-v1",
        "status": "completed",
        "evidence_scope": (
            "synthetic cognitive suite and synthetic long-context retrieval; "
            "not a general intelligence result"
        ),
        "model": {
            "model_id": model_id,
            "model_family": args.model,
            "parameter_count": parameter_count,
            "checkpoint_sha256": _sha256_file(args.checkpoint),
            "candidate_id": (model_id if args.model not in {"foundation-a", "foundation-b"} else None),
            "hard_runtime_context_limit_bytes": max_context,
            "training_context_bytes": training_context,
        },
        "evaluation": {
            "seed": args.seed,
            "tokenizer": "identity_utf8_byte_v1",
            "device": str(device),
            "threads": args.threads,
            "benchmark_base_split": {
                "split_semantics": (
                    "base split generated by the benchmark; evaluator does not assume "
                    "the model trained on these exact examples"
                ),
                "examples": len(in_distribution),
                "sha256": _digest_examples(in_distribution),
                "per_task": _aggregate(in_distribution, in_scores),
            },
            "heldout_suite": {
                "examples": len(heldout),
                "sha256": _digest_examples(heldout),
                "per_task": _aggregate(heldout, heldout_scores),
            },
            "long_context_retrieval": {
                "generator": "synthetic_single_fact_with_positioned_noise_v1",
                "context_lengths_bytes": args.context_lengths,
                "evidence_positions": args.evidence_positions,
                "repetitions_per_position": args.long_context_repetitions,
                "results": context_results,
            },
        },
        "reproducibility": {
            "checkpoint_path_label": args.checkpoint.name,
            "checkpoint_provenance": args.checkpoint_provenance,
            "family_manifest_sha256": (
                _sha256_file(args.family_manifest)
                if args.model in {"transformer", "state_space", "rwkv", "linear_attention"}
                else None
            ),
            "anc_model_manifest_sha256": (
                _sha256_file(args.anc_model_manifest) if args.model == "anc_omega" else None
            ),
            "repository_commit": _git_commit(),
        },
        "runtime": {
            "wall_seconds": time.perf_counter() - started,
            "process_peak_rss_bytes": _peak_rss_bytes(),
            "cuda_peak_allocated_bytes": (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            ),
            "cuda_peak_reserved_bytes": (
                torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
            ),
        },
        "limitations": [
            "Current cognitive tasks and long-context retrieval are synthetic diagnostics.",
            "A model context limit is not evidence that the context is effectively usable.",
            "No held-out natural-language, independently authored, or contamination-audited suite is included.",
            "AMA-Bench and other held-out real-text tasks require a separate model-in-the-loop adapter.",
            "Synthetic results do not establish broad intelligence or AGI capability.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(args.output)
    print(json.dumps({
        "status": report["status"],
        "model_id": model_id,
        "parameters": parameter_count,
        "heldout_suite_sha256": report["evaluation"]["heldout_suite"]["sha256"],
        "report": str(args.output),
    }), flush=True)
    return report


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
