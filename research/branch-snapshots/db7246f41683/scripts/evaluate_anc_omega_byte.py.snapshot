"""Read-only reference evaluation of approved native ANC-Ω Byte checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

try:
    from scripts import train_agi_100m_linear_attention as trainer
except ModuleNotFoundError:
    import train_agi_100m_linear_attention as trainer

MANIFEST = (
    trainer.ROOT / "experiments/architecture-search/agi-100m-anc-omega-reference-v1.json"
)
SCHEMA = "agi-100m-anc-omega-checkpoint-v1"
MAX_INPUT_BYTES = 1_048_576
CONTRACT_KEYS = {
    "corpus_sha256", "model_manifest_sha256", "seed", "token_budget", "batch_size",
    "sequence_length", "gradient_accumulation_steps", "activation_checkpoint_chunk_size",
    "learning_rate", "weight_decay", "gradient_clip_norm", "warmup_ratio", "precision",
    "eval_batches", "model_family", "model_implementation",
}


def _digest(value: str) -> str:
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected an explicit lowercase SHA-256")
    return value


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _bind_contract(
    checkpoint: dict[str, Any],
    *,
    corpus_sha256: str,
    manifest_sha256: str,
    parameter_count: int,
    max_context: int,
) -> tuple[int, str]:
    """Check production metadata against independent identities before model construction."""
    if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != SCHEMA:
        raise ValueError("unsupported ANC-Ω checkpoint schema")
    contract = checkpoint.get("contract")
    if not isinstance(contract, dict) or set(contract) - {"adjoint"} != CONTRACT_KEYS:
        raise ValueError("checkpoint contract fields do not match ANC-Ω v1")
    expected = {
        "corpus_sha256": _digest(corpus_sha256),
        "model_manifest_sha256": _digest(manifest_sha256),
        "model_family": "anc_omega",
        "model_implementation": trainer.ANC_ARCHITECTURE,
    }
    for key, value in expected.items():
        if contract[key] != value:
            raise ValueError(f"checkpoint {key} does not match expected identity")
    if checkpoint.get("parameter_count") != parameter_count:
        raise ValueError("checkpoint parameter count does not match manifest")
    adjoint = contract.get("adjoint", "serial_reference")
    if adjoint not in ("serial_reference", "tree_v1", "newton_tree_v1", "reference_order_cpu_v1") or (
        adjoint == "serial_reference" and "adjoint" in contract
    ):
        raise ValueError("checkpoint training backend is unsupported")
    for key in (
        "token_budget", "batch_size", "sequence_length", "gradient_accumulation_steps",
        "activation_checkpoint_chunk_size", "eval_batches",
    ):
        if not _positive_int(contract[key]):
            raise ValueError(f"invalid checkpoint {key}")
    if type(contract["seed"]) is not int or contract["sequence_length"] > max_context:
        raise ValueError("invalid checkpoint seed or sequence length")
    for key in ("learning_rate", "weight_decay", "gradient_clip_norm", "warmup_ratio"):
        value = contract[key]
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"invalid checkpoint {key}")
    if not (
        contract["learning_rate"] > 0 and contract["weight_decay"] >= 0
        and contract["gradient_clip_norm"] > 0 and 0 < contract["warmup_ratio"] < 1
        and contract["precision"] in ("float32", "bfloat16", "float16")
    ):
        raise ValueError("invalid checkpoint optimizer settings or precision")
    if adjoint == "reference_order_cpu_v1" and contract["precision"] != "float32":
        raise ValueError("invalid reference-order CPU training precision")
    budget = trainer.steps_for_budget(
        contract["token_budget"], contract["batch_size"], contract["sequence_length"],
        contract["gradient_accumulation_steps"],
    )
    completed = trainer.validate_checkpoint_contract(
        checkpoint, contract, budget, expected_schema=SCHEMA,
    )
    if completed < 1 or type(checkpoint["processed_tokens"]) is not int:
        raise ValueError("requires a completed optimizer step and integer Byte accounting")
    return completed, adjoint


def _load_exact_state(model: torch.nn.Module, state: object) -> None:
    expected = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("checkpoint tensor keys differ")
    for key, tensor in state.items():
        ref = expected[key]
        if (
            type(tensor) is not torch.Tensor or tensor.shape != ref.shape
            or tensor.dtype != ref.dtype or tensor.layout != torch.strided
            or not bool(torch.isfinite(tensor).all())
        ):
            raise ValueError(f"checkpoint tensor {key} has invalid shape, dtype, or values")
    model.load_state_dict(state, strict=True)


@torch.inference_mode()
def _score_bytes(
    model: torch.nn.Module, data: bytes, context: int, device: torch.device,
) -> dict[str, int | float]:
    """Reset every context; score each next byte exactly once, excluding only byte 0."""
    if len(data) < 2 or context < 1:
        raise ValueError("at least two input bytes and a positive context are required")
    ids = torch.tensor(list(data), dtype=torch.long, device=device)
    terms = []
    for start in range(0, len(data) - 1, context):
        end = min(start + context, len(data) - 1)
        logits = model(ids[start:end].unsqueeze(0))
        if logits.shape != (1, end - start, 256) or not bool(torch.isfinite(logits).all()):
            raise ValueError("expected finite 256-way Byte logits at every input position")
        terms.append(float(F.cross_entropy(
            logits[0], ids[start + 1:end + 1], reduction="none",
        ).double().sum()))
    nats = math.fsum(terms)
    return {
        "input_bytes": len(data), "scored_bytes": len(data) - 1,
        "windows": len(terms), "bits_per_byte": nats / (math.log(2) * (len(data) - 1)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Verify upstream approval evidence, provenance and weights before any score."""
    if args.threads < 1:
        raise ValueError("threads must be positive")
    eval_digest = _digest(args.eval_sha256)
    ckpt_digest = _digest(args.checkpoint_sha256)
    if args.eval_file.resolve() == args.corpus.resolve():
        raise ValueError("eval input must differ from training corpus path")
    with args.eval_file.open("rb") as source:
        data = source.read(MAX_INPUT_BYTES + 1)
    if not 2 <= len(data) <= MAX_INPUT_BYTES:
        raise ValueError("evaluation input must contain 2–1048576 bytes")
    if hashlib.sha256(data).hexdigest() != eval_digest:
        raise ValueError("evaluation input digest differs")
    data.decode("utf-8", errors="strict")
    release = trainer.validate_release_manifest(args.corpus, args.corpus_manifest)
    manifest, candidate = trainer.load_model_candidate(MANIFEST)
    if manifest["schema_version"] != "agi-100m-anc-omega-reference-v1" or (
        candidate["family"] != "anc_omega"
    ):
        raise ValueError("requires canonical ANC-Ω Byte reference manifest")
    if trainer.corpus_sha256(args.checkpoint) != ckpt_digest:
        raise ValueError("checkpoint digest differs")
    max_context = int(manifest["architecture"]["context_length"])
    parameter_count = int(manifest["parameter_accounting"]["formula_trainable_parameters"])
    if not 1 <= args.context <= max_context:
        raise ValueError("evaluation context exceeds model limits")
    device = trainer._resolve_device(args.device)
    torch.set_num_threads(args.threads)
    # Use the safe tensor-only unpickler; never fall back to the unrestricted loader.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    steps, adjoint = _bind_contract(
        checkpoint, corpus_sha256=release["sha256"],
        manifest_sha256=trainer.corpus_sha256(MANIFEST),
        parameter_count=parameter_count, max_context=max_context,
    )
    # Always evaluate the exact serial reference; the field below records training lineage.
    model = trainer.build_training_model(candidate, activation_checkpoint_chunk_size=1)
    if model.count_parameters() != parameter_count:
        raise ValueError("constructed model parameter count differs")
    _load_exact_state(model, checkpoint["model_state_dict"])
    del checkpoint
    model.to(device).eval()
    report = _score_bytes(model, data, args.context, device)
    return {
        "schema_version": "agi-100m-anc-omega-byte-eval-v1",
        "implementation": trainer.ANC_ARCHITECTURE,
        "checkpoint_sha256": ckpt_digest, "eval_sha256": eval_digest,
        "training_corpus_sha256": release["sha256"], "completed_steps": steps,
        "parameter_count": parameter_count, "training_adjoint": adjoint,
        "eval_backend": "torch_serial", "dtype": "float32", "device": str(device),
        "context": args.context, "reset": "independent_windows_no_bos",
        "eval_disjointness_verified": False, **report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("corpus", "corpus-manifest", "checkpoint", "eval-file"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("checkpoint-sha256", "eval-sha256"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    try:
        report = run(parser.parse_args())
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"evaluation refused: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
