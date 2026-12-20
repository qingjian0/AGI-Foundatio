"""Train the AGI-100M byte-language-model reference on an approved corpus release.

The trainer streams random byte windows from the prepared 2B-byte corpus via
the repository's read-only mmap sampler. A real run requires a release
manifest with all 14 active source approvals and a matching SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

try:
    from scripts.train_agi_10m_candidate import (
        ByteCorpus,
        corpus_sha256,
        evaluate,
        optimizer_for,
        scheduled_learning_rate,
    )
except ModuleNotFoundError:
    from train_agi_10m_candidate import (
        ByteCorpus,
        corpus_sha256,
        evaluate,
        optimizer_for,
        scheduled_learning_rate,
    )

try:
    from scripts.corpus_provenance import read_json_document
    from scripts.validate_source_review_decisions import validate_packet
except ModuleNotFoundError:
    from corpus_provenance import read_json_document
    from validate_source_review_decisions import validate_packet

try:
    from scripts.checkpoint_runtime_contract import validate_resume_runtime
except ModuleNotFoundError:
    from checkpoint_runtime_contract import validate_resume_runtime

from agi_ai.anc_omega import ARCHITECTURE as ANC_ARCHITECTURE
from agi_ai.anc_omega import ANCOmegaModel
from agi_ai.linear_attention_family import LinearAttentionFamilyModel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_MANIFEST = (
    ROOT / "experiments/architecture-search/agi-100m-linear-attention-reference-v1.json"
)
DEFAULT_OUTPUT_DIR = Path("agi-100m-run")
DEFAULT_SOURCE_REGISTRY = ROOT / "corpus/source-registry-v1.json"
DEFAULT_MIXTURE = ROOT / "corpus/mixture-v1.json"
DEFAULT_APPROVALS = ROOT / "corpus/approvals-v1.json"
DEFAULT_SOURCE_REVIEW_PACKET = ROOT / "corpus/source-review-decisions-v1.json"
EXPECTED_CORPUS_BYTES = 2_000_000_000
EXPECTED_ACTIVE_APPROVALS = 14


def load_model_candidate(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate the immutable 100M JSON architecture manifest into a candidate."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    architecture = manifest["architecture"]
    family = manifest["family"]
    factors = {
        "recurrent_update": architecture["recurrent_update"],
        "position": architecture["position"],
        "depth": int(architecture["layer_count"]),
        "context": int(architecture["context_length"]),
    }
    if family == "linear_attention":
        factors.update(
            kernel_map=architecture["kernel_map"],
            feature_dim=int(architecture["feature_dim"]),
        )
    elif family == "anc_omega":
        if architecture["vocabulary_size"] != 256 or not architecture["tied_input_output_embeddings"]:
            raise ValueError("ANC-Omega requires tied 256-byte embeddings")
        factors.update(
            hidden_width=int(architecture["hidden_width"]),
            group_dim=int(architecture["group_dim"]),
            feed_forward_width=int(architecture["feed_forward_width"]),
            contraction_bound=float(architecture["contraction_bound"]),
        )
    else:
        raise ValueError(f"unsupported 100M training family: {family!r}")
    candidate = {
        "family": family,
        "parameter_target": int(manifest["target_trainable_parameters"]),
        "parameter_tolerance_pct": float(manifest["parameter_tolerance_pct"]),
        "factors": factors,
    }
    return manifest, candidate


def build_training_model(
    candidate: dict[str, Any], *, activation_checkpoint_chunk_size: int, tree_adjoint: bool = False, newton: bool = False,
    serial_backward: bool = False,
) -> torch.nn.Module:
    """Keep the existing baseline and select ANC only via an explicit manifest."""
    model_type = {
        "linear_attention": LinearAttentionFamilyModel,
        "anc_omega": ANCOmegaModel,
    }.get(candidate["family"])
    if model_type is None:
        raise ValueError(f"unsupported 100M training family: {candidate['family']!r}")
    tree_adjoint = tree_adjoint or newton or serial_backward
    if tree_adjoint and candidate["family"] != "anc_omega":
        raise ValueError("tree adjoint requires anc_omega")
    model = model_type(
        candidate, activation_checkpoint_chunk_size=activation_checkpoint_chunk_size,
    )
    return model.use_tree_adjoint(newton=newton, serial_backward=serial_backward) if tree_adjoint else model


def training_schema_prefix(candidate: dict[str, Any]) -> str:
    if candidate["family"] == "linear_attention":
        return "agi-100m-linear-attention"
    if candidate["family"] == "anc_omega":
        return "agi-100m-anc-omega"
    raise ValueError(f"unsupported 100M training family: {candidate['family']!r}")


def steps_for_budget(
    token_budget: int,
    batch_size: int,
    sequence_length: int,
    gradient_accumulation_steps: int,
) -> int:
    """Compute exact optimizer updates; never silently drop a partial batch."""
    values = (token_budget, batch_size, sequence_length, gradient_accumulation_steps)
    if min(values) < 1:
        raise ValueError("token budget, batch size, sequence length, and accumulation must be positive")
    tokens_per_update = batch_size * sequence_length * gradient_accumulation_steps
    if token_budget % tokens_per_update:
        raise ValueError(
            f"token_budget {token_budget} must be divisible by "
            f"batch_size * sequence_length * gradient_accumulation_steps "
            f"({tokens_per_update})"
        )
    return token_budget // tokens_per_update


def validate_release_manifest(
    corpus_path: Path,
    release_manifest_path: Path,
    *,
    expected_target_bytes: int = EXPECTED_CORPUS_BYTES,
    required_approvals: int = EXPECTED_ACTIVE_APPROVALS,
    registry_path: Path = DEFAULT_SOURCE_REGISTRY,
    mixture_path: Path = DEFAULT_MIXTURE,
    approvals_path: Path = DEFAULT_APPROVALS,
    review_packet_path: Path = DEFAULT_SOURCE_REVIEW_PACKET,
) -> dict[str, Any]:
    """Validate corpus, source evidence, pins, quotas, and release hashes."""
    release, release_digest = read_json_document(release_manifest_path)
    registry, registry_digest = read_json_document(registry_path)
    mixture, mixture_digest = read_json_document(mixture_path)
    approval_manifest, approvals_digest = read_json_document(approvals_path)
    review_packet, review_digest = read_json_document(review_packet_path)
    provenance = {
        "release_manifest_sha256": release_digest["sha256"],
        "source_registry_sha256": registry_digest["sha256"],
        "mixture_sha256": mixture_digest["sha256"],
        "source_approvals_sha256": approvals_digest["sha256"],
        "source_review_packet_sha256": review_digest["sha256"],
    }
    review_audit = validate_packet(
        registry,
        mixture,
        review_packet,
        approval_manifest,
        registry_blob_sha1=registry_digest["git_blob_sha1"],
        mixture_blob_sha1=mixture_digest["git_blob_sha1"],
        strict_approved=True,
    )
    if review_audit["status"] != "all_active_sources_approved":
        details = review_audit["errors"] or review_audit["pending_source_ids"]
        raise ValueError("source review evidence gate failed: " + "; ".join(details))
    packet_sha256 = review_digest["sha256"]
    packet_git_blob_sha1 = review_digest["git_blob_sha1"]
    if release.get("source_review_packet_sha256") != packet_sha256:
        raise ValueError("release source-review packet SHA-256 does not match current packet")
    if release.get("source_review_packet_git_blob_sha1") != packet_git_blob_sha1:
        raise ValueError("release source-review packet Git blob SHA-1 does not match current packet")
    for field in ("source_registry_sha256", "mixture_sha256", "source_approvals_sha256"):
        if release.get(field) != provenance[field]:
            raise ValueError(f"release {field} does not match the validated metadata")
    if release.get("source_review_audit_schema") != review_audit["schema_version"]:
        raise ValueError("release source-review audit schema does not match current validator")
    if release.get("status") != "prepared":
        raise ValueError("corpus release status must be 'prepared'")
    target_bytes = int(release.get("target_bytes", -1))
    actual_bytes = int(release.get("actual_bytes", -1))
    if target_bytes != expected_target_bytes or actual_bytes != expected_target_bytes:
        raise ValueError(
            f"corpus release must contain exactly {expected_target_bytes:,} bytes"
        )
    if corpus_path.stat().st_size != expected_target_bytes:
        raise ValueError("corpus file size does not match the approved release byte count")
    if release.get("source_registry_version") != registry.get("schema_version"):
        raise ValueError("release source-registry version does not match the current registry")
    if release.get("mixture_version") != mixture.get("schema_version"):
        raise ValueError("release mixture version does not match the current mixture")

    allocation_rows = [
        (row["source_id"], int(row["target_bytes"]), category["category"])
        for category in mixture["categories"]
        for row in category["allocations"]
    ]
    allocations = {source_id: (quota, category) for source_id, quota, category in allocation_rows}
    if len(allocations) != len(allocation_rows):
        raise ValueError("mixture contains duplicate active source allocations")
    if len(allocations) != required_approvals:
        raise ValueError(f"current mixture must contain {required_approvals} active sources")
    if sum(quota for quota, _ in allocations.values()) != expected_target_bytes:
        raise ValueError("current mixture allocations do not equal the exact corpus target")

    source_map = {
        row["source_id"]: row
        for row in registry["sources"]
        if isinstance(row, dict) and row.get("source_id")
    }
    if not set(allocations).issubset(source_map):
        raise ValueError("current mixture references a source missing from the source registry")

    approvals = release.get("source_approvals")
    if not isinstance(approvals, list) or len(approvals) != required_approvals:
        raise ValueError(f"release must record {required_approvals} active source approvals")
    if any(not isinstance(value, str) or not value.strip() for value in approvals):
        raise ValueError("source approval identifiers must be non-empty strings")
    if len(set(approvals)) != required_approvals:
        raise ValueError("source approval identifiers must be unique")

    approval_rows = approval_manifest.get("approved_sources", [])
    approval_map = {
        row.get("source_id"): row
        for row in approval_rows
        if isinstance(row, dict) and row.get("source_id")
    }
    if len(approval_map) != len(approval_rows):
        raise ValueError("approval source IDs must be unique and non-empty")
    if set(approval_map) != set(allocations):
        raise ValueError("approvals-v1.json must approve every active source and no inactive source")

    source_stats = release.get("source_stats")
    if not isinstance(source_stats, dict) or set(source_stats) != set(allocations):
        raise ValueError("release source_stats must cover every active source exactly once")
    pinned_approval_ids = []
    for source_id, (quota, category) in allocations.items():
        stats = source_stats[source_id]
        source = source_map[source_id]
        if stats.get("target_bytes") != quota or stats.get("written_bytes") != quota:
            raise ValueError(f"{source_id} does not meet its exact source byte quota")
        if stats.get("category") != category:
            raise ValueError(f"{source_id} category does not match the current mixture")
        if source.get("category") != category:
            raise ValueError(f"{source_id} source-registry category does not match the current mixture")
        if source.get("access_status") != "public":
            raise ValueError(f"{source_id} is not marked publicly accessible in the source registry")
        revision = source.get("revision")
        if not isinstance(revision, str) or len(revision) != 40:
            raise ValueError(f"{source_id} does not have a pinned 40-character source revision")
        if stats.get("dataset_id") != source.get("dataset_id"):
            raise ValueError(f"{source_id} dataset ID does not match the source registry")
        if stats.get("revision") != revision:
            raise ValueError(f"{source_id} pinned revision does not match the source registry")
        approval_id = stats.get("approval_id")
        if not isinstance(approval_id, str) or not approval_id.strip():
            raise ValueError(f"{source_id} is missing its source approval ID")
        approval = approval_map[source_id]
        required_fields = (
            "approval_id", "reviewer", "reviewed_at", "license_basis", "permitted_use"
        )
        missing = [field for field in required_fields if not approval.get(field)]
        if missing:
            raise ValueError(
                f"{source_id} approval is missing fields: {', '.join(missing)}"
            )
        if approval.get("decision") != "approved":
            raise ValueError(f"{source_id} approval decision is not approved")
        if approval.get("approval_id") != approval_id:
            raise ValueError(f"{source_id} release approval ID does not match approvals-v1.json")
        evidence_pairs = (
            ("approval_evidence_snapshot_sha256", "evidence_snapshot_sha256"),
            ("approval_evidence_snapshot_uri", "evidence_snapshot_uri"),
            ("source_card_url", "source_card_url"),
            ("license_terms_url", "license_terms_url"),
        )
        for stats_field, approval_field in evidence_pairs:
            if stats.get(stats_field) != approval.get(approval_field):
                raise ValueError(
                    f"{source_id} release {stats_field} does not match approval evidence"
                )
        pinned_approval_ids.append(approval_id)
    if set(pinned_approval_ids) != set(approvals):
        raise ValueError("source approval list does not match per-source approval records")

    declared_hash = release.get("sha256")
    if not isinstance(declared_hash, str) or len(declared_hash) != 64:
        raise ValueError("release manifest must contain a SHA-256 digest")
    actual_hash = corpus_sha256(corpus_path)
    if actual_hash.lower() != declared_hash.lower():
        raise ValueError("corpus SHA-256 does not match the release manifest")
    return {
        "status": "verified",
        "target_bytes": target_bytes,
        "actual_bytes": actual_bytes,
        "sha256": actual_hash,
        "source_approvals": approvals,
        "active_source_ids": sorted(allocations),
        "release_manifest_path_label": release_manifest_path.name,
        "provenance": provenance,
    }


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_torch_save(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def validate_checkpoint_contract(
    checkpoint: dict[str, Any],
    expected_contract: dict[str, Any],
    total_steps: int,
    *,
    expected_schema: str = "agi-100m-linear-attention-checkpoint-v1",
) -> int:
    if checkpoint.get("schema_version") != expected_schema:
        raise ValueError("unsupported checkpoint schema")
    if checkpoint.get("contract") != expected_contract:
        raise ValueError("checkpoint contract differs from corpus or training configuration")
    completed_steps = checkpoint.get("completed_steps")
    if isinstance(completed_steps, bool) or not isinstance(completed_steps, int):
        raise TypeError("checkpoint completed_steps must be an integer")
    if not 0 <= completed_steps <= total_steps:
        raise ValueError("checkpoint completed_steps is outside the requested budget")
    for key in ("model_state_dict", "optimizer_state_dict", "train_rng_state", "torch_rng_state"):
        if key not in checkpoint:
            raise ValueError(f"checkpoint is missing required state: {key}")
    processed_tokens = checkpoint.get("processed_tokens")
    expected_tokens = completed_steps * (
        expected_contract["batch_size"]
        * expected_contract["sequence_length"]
        * expected_contract["gradient_accumulation_steps"]
    )
    if (
        isinstance(processed_tokens, bool)
        or not isinstance(processed_tokens, int)
        or processed_tokens != expected_tokens
    ):
        raise ValueError("checkpoint processed_tokens disagrees with completed_steps")
    return completed_steps


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return device


def checkpoint_runtime_contract(device: torch.device) -> dict[str, Any]:
    """Capture settings that may alter RNG, arithmetic or replay semantics."""
    cuda = device.type == "cuda"
    index = device.index
    if cuda and index is None:
        index = torch.cuda.current_device()
    return {
        "device_type": device.type,
        "device_index": index,
        "torch_version": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_count": torch.cuda.device_count() if cuda else 0,
        "cuda_version": torch.version.cuda if cuda else None,
        "cuda_devices": [
            (torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
            for i in range(torch.cuda.device_count())
        ] if cuda else [],
        "cuda_allow_tf32": torch.backends.cuda.matmul.allow_tf32 if cuda else False,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32 if cuda else False,
        "cudnn_deterministic": torch.backends.cudnn.deterministic if cuda else False,
        "cudnn_benchmark": torch.backends.cudnn.benchmark if cuda else False,
        "cudnn_version": torch.backends.cudnn.version() if cuda else None,
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG") if cuda else None,
    }


def dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Validate model dimensions, corpus splits, and update-budget arithmetic only."""
    if not args.corpus.is_file():
        raise FileNotFoundError(f"corpus not found: {args.corpus}")
    manifest, candidate = load_model_candidate(args.model_manifest)
    steps = steps_for_budget(
        args.token_budget,
        args.batch_size,
        args.sequence_length,
        args.gradient_accumulation_steps,
    )
    with torch.device("meta"):
        model = build_training_model(
            candidate,
            activation_checkpoint_chunk_size=args.activation_checkpoint_chunk_size,
            tree_adjoint=getattr(args, "anc_tree_adjoint", False),
            newton=getattr(args, "anc_newton", False),
            serial_backward=getattr(args, "anc_serial_adjoint", False),
        )
    actual = model.count_parameters()
    expected = int(manifest["parameter_accounting"]["formula_trainable_parameters"])
    if actual != expected:
        raise AssertionError(f"model parameter count {actual:,} != manifest {expected:,}")
    with ByteCorpus(args.corpus) as corpus:
        for split in ("train", "validation", "test"):
            corpus.sample_start(split, args.sequence_length, random.Random(args.seed))
        split_sizes = {
            split: corpus.bounds(split)[1] - corpus.bounds(split)[0]
            for split in ("train", "validation", "test")
        }
    return {
        "status": "dry_run_passed",
        "model_parameters": actual,
        "sequence_length": args.sequence_length,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "token_budget": args.token_budget,
        "optimizer_steps": steps,
        "corpus_bytes": args.corpus.stat().st_size,
        "split_sizes": split_sizes,
        "activation_checkpoint_chunk_size": args.activation_checkpoint_chunk_size,
        "training_started": False,
        "release_approval_check": "skipped_for_synthetic_CI_fixture",
    }


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    if args.dry_run:
        return dry_run(args)
    if not args.corpus.is_file():
        raise FileNotFoundError(f"corpus not found: {args.corpus}")
    if args.corpus_manifest is None:
        raise ValueError("--corpus-manifest is required for every real training run")
    if args.threads < 1 or args.eval_batches < 1:
        raise ValueError("threads and eval_batches must be positive")
    if not 0.0 < args.warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must be in (0, 1)")
    if args.precision not in {"float32", "bfloat16", "float16"}:
        raise ValueError("precision must be float32, bfloat16, or float16")

    release = validate_release_manifest(args.corpus, args.corpus_manifest)
    manifest, candidate = load_model_candidate(args.model_manifest)
    context_limit = int(manifest["architecture"]["context_length"])
    if args.sequence_length > context_limit:
        raise ValueError(
            f"sequence_length {args.sequence_length} exceeds model context {context_limit}"
        )
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.gradient_clip_norm <= 0:
        raise ValueError("learning rate and gradient clip must be positive; weight decay non-negative")
    if args.activation_checkpoint_chunk_size < 1:
        raise ValueError("activation checkpoint chunk size must be positive")
    if args.checkpoint_every < 1:
        raise ValueError("checkpoint interval must be positive")
    total_steps = steps_for_budget(
        args.token_budget,
        args.batch_size,
        args.sequence_length,
        args.gradient_accumulation_steps,
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device = _resolve_device(args.device)
    if args.precision != "float32" and device.type != "cuda":
        raise ValueError("bfloat16/float16 autocast is supported only on CUDA in this trainer")

    torch.backends.cuda.matmul.allow_tf32 = device.type == "cuda"
    model = build_training_model(
        candidate,
        activation_checkpoint_chunk_size=args.activation_checkpoint_chunk_size,
        tree_adjoint=getattr(args, "anc_tree_adjoint", False),
        newton=getattr(args, "anc_newton", False),
        serial_backward=getattr(args, "anc_serial_adjoint", False),
    ).to(device)
    parameter_count = model.count_parameters()
    expected_count = int(manifest["parameter_accounting"]["formula_trainable_parameters"])
    if parameter_count != expected_count:
        raise RuntimeError(
            f"instantiated parameter count {parameter_count:,} != manifest {expected_count:,}"
        )

    optimizer = optimizer_for(model, args.learning_rate, args.weight_decay)
    use_autocast = args.precision != "float32"
    amp_dtype = torch.bfloat16 if args.precision == "bfloat16" else torch.float16
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "float16")
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=args.precision == "float16")
    train_rng = random.Random(args.seed)
    checkpoint_path = args.output_dir / f"seed-{args.seed}-checkpoint.pt"
    manifest_sha256 = hashlib.sha256(args.model_manifest.read_bytes()).hexdigest()
    schema_prefix = training_schema_prefix(candidate)
    checkpoint_schema = f"{schema_prefix}-checkpoint-v1"
    checkpoint_contract = {
        "corpus_sha256": release["sha256"],
        "corpus_provenance": release.get("provenance"),
        "model_manifest_sha256": manifest_sha256,
        "seed": args.seed,
        "token_budget": args.token_budget,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "activation_checkpoint_chunk_size": args.activation_checkpoint_chunk_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "gradient_clip_norm": args.gradient_clip_norm,
        "warmup_ratio": args.warmup_ratio,
        "precision": args.precision,
        "eval_batches": args.eval_batches,
    }

    if candidate["family"] == "anc_omega":
        checkpoint_contract.update({
            "model_family": "anc_omega",
            "model_implementation": ANC_ARCHITECTURE,
        })

        if getattr(args, "anc_serial_adjoint", False):
            checkpoint_contract["adjoint"] = (
                "newton_serial_v1" if getattr(args, "anc_newton", False) else "serial_v1"
            )
        elif getattr(args, "anc_newton", False):
            checkpoint_contract["adjoint"] = "newton_tree_v1"
        elif getattr(args, "anc_tree_adjoint", False):
            checkpoint_contract["adjoint"] = "tree_v1"

    runtime_contract = checkpoint_runtime_contract(device)
    start_step = 0
    processed_tokens = 0
    elapsed_before_resume = 0.0
    last_loss = float("nan")
    last_grad_norm = float("nan")
    if args.resume_from is not None:
        # Stage on CPU so RNG byte tensors stay on the host and checkpoint
        # weights do not create a second full model allocation on CUDA.
        saved = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        start_step = validate_checkpoint_contract(
            saved, checkpoint_contract, total_steps, expected_schema=checkpoint_schema,
        )
        validate_resume_runtime(saved, runtime_contract, args.precision)
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scaler.load_state_dict(saved["scaler_state_dict"])
        train_rng.setstate(saved["train_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
        processed_tokens = int(saved["processed_tokens"])
        elapsed_before_resume = float(saved.get("elapsed_seconds", 0.0))
        last_loss = float(saved.get("last_loss", float("nan")))
        last_grad_norm = float(saved.get("last_grad_norm", float("nan")))
        del saved
        print(json.dumps({
            "status": "resumed",
            "checkpoint": str(args.resume_from),
            "completed_steps": start_step,
            "total_steps": total_steps,
        }), flush=True)

    started = time.perf_counter()
    log_interval = max(1, total_steps // 10)

    def save_checkpoint(completed_steps: int) -> None:
        elapsed = elapsed_before_resume + time.perf_counter() - started
        state = {
            "schema_version": checkpoint_schema,
            "contract": checkpoint_contract,
            "runtime_contract": runtime_contract,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "parameter_count": parameter_count,
            "completed_steps": completed_steps,
            "processed_tokens": processed_tokens,
            "train_rng_state": train_rng.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "elapsed_seconds": elapsed,
            "last_loss": last_loss,
            "last_grad_norm": last_grad_norm,
        }
        _atomic_torch_save(checkpoint_path, state)

    if start_step == total_steps:
        print("Checkpoint already reached the requested token budget; running final evaluation.", flush=True)

    with ByteCorpus(args.corpus) as corpus:
        for split in ("train", "validation", "test"):
            corpus.sample_start(split, args.sequence_length, random.Random(args.seed))
        model.train()
        for step in range(start_step, total_steps):
            learning_rate = scheduled_learning_rate(
                step, total_steps, args.learning_rate, args.warmup_ratio
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.zero_grad(set_to_none=True)
            update_loss = 0.0

            for _ in range(args.gradient_accumulation_steps):
                inputs, targets = corpus.sample_batch(
                    "train",
                    args.batch_size,
                    args.sequence_length,
                    train_rng,
                    device,
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=use_autocast,
                ):
                    logits = model(inputs)
                    if not isinstance(logits, Tensor):
                        raise TypeError("model must return a logits tensor")
                    loss = F.cross_entropy(
                        logits.reshape(-1, 256), targets.reshape(-1)
                    )
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"non-finite loss at optimizer step {step + 1}")
                update_loss += float(loss.detach()) / args.gradient_accumulation_steps
                scaled_loss = loss / args.gradient_accumulation_steps
                if args.precision == "float16":
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                processed_tokens += targets.numel()

            if args.precision == "float16":
                scaler.unscale_(optimizer)
            parameters = [
                parameter for parameter in model.parameters() if parameter.requires_grad
            ]
            if any(
                parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())
                for parameter in parameters
            ):
                raise FloatingPointError(f"missing or non-finite gradient at step {step + 1}")
            grad_norm = torch.nn.utils.clip_grad_norm_(
                parameters, max_norm=args.gradient_clip_norm
            )
            if not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError(f"non-finite gradient norm at step {step + 1}")
            if args.precision == "float16":
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            last_loss = update_loss
            last_grad_norm = float(grad_norm.detach())
            elapsed_total = elapsed_before_resume + time.perf_counter() - started
            if (step + 1) % args.checkpoint_every == 0 or step + 1 == total_steps:
                save_checkpoint(step + 1)
            if (step + 1) % log_interval == 0 or step + 1 == total_steps:
                elapsed = max(elapsed_total, 1e-9)
                print(json.dumps({
                    "step": step + 1,
                    "total_steps": total_steps,
                    "tokens_processed": processed_tokens,
                    "loss_nats_per_byte": last_loss,
                    "bits_per_byte": last_loss / math.log(2.0),
                    "learning_rate": learning_rate,
                    "gradient_norm_pre_clip": last_grad_norm,
                    "tokens_per_second": processed_tokens / elapsed,
                }), flush=True)

        validation = evaluate(
            model,
            corpus,
            "validation",
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            batches=args.eval_batches,
            seed=args.seed + 10_000,
            device=device,
        )
        test = evaluate(
            model,
            corpus,
            "test",
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            batches=args.eval_batches,
            seed=args.seed + 20_000,
            device=device,
        )

    elapsed = max(elapsed_before_resume + time.perf_counter() - started, 1e-9)
    output_dir = args.output_dir
    report_path = output_dir / f"seed-{args.seed}-report.json"
    runtime_manifest = model.parameter_manifest()
    report = {
        "schema_version": f"{schema_prefix}-training-run-v1",
        "status": "completed",
        "model": {
            "source_candidate": manifest["source_candidate"],
            "family": manifest["family"],
            "trainable_parameters": parameter_count,
            "architecture": runtime_manifest["solution"],
            "activation_checkpoint": runtime_manifest["activation_checkpoint"],
        },
        "corpus": {
            "path_label": args.corpus.name,
            "bytes": release["actual_bytes"],
            "sha256": release["sha256"],
            "release_manifest": release["release_manifest_path_label"],
            "provenance": release.get("provenance"),
            "source_approvals": release["source_approvals"],
            "tokenizer": "identity_utf8_byte_v1",
            "split_policy": {"train": 0.90, "validation": 0.05, "test": 0.05},
        },
        "training": {
            "resumed_from": str(args.resume_from) if args.resume_from else None,
            "checkpoint_every": args.checkpoint_every,
            "seed": args.seed,
            "token_budget": args.token_budget,
            "tokens_processed": processed_tokens,
            "optimizer_steps": total_steps,
            "batch_size": args.batch_size,
            "sequence_length": args.sequence_length,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "optimizer": "AdamW",
            "betas": [0.9, 0.95],
            "epsilon": 1e-8,
            "weight_decay": args.weight_decay,
            "gradient_clip_norm": args.gradient_clip_norm,
            "learning_rate": args.learning_rate,
            "schedule": "linear_warmup_then_cosine_to_10_percent",
            "warmup_ratio": args.warmup_ratio,
            "precision": args.precision,
            "device": str(device),
            "threads": args.threads,
            "runtime_contract": runtime_contract,
            "elapsed_seconds": elapsed,
            "mean_tokens_per_second": processed_tokens / elapsed,
            "last_training_loss_nats_per_byte": last_loss,
            "last_gradient_norm_pre_clip": last_grad_norm,
            "peak_rss_bytes": _peak_rss_bytes(),
            "cuda_peak_memory_bytes": (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            ),
        },
        "validation": validation,
        "test": test,
        "training_release_status": release.get("status", "missing"),
        "formal_training_run": release.get("status") == "verified",
        "capability_claim": "none; byte-language-model training run only",
    }
    save_checkpoint(total_steps)
    _atomic_write_json(report_path, report)
    print(json.dumps({
        "status": report["status"],
        "seed": args.seed,
        "steps": total_steps,
        "tokens_processed": processed_tokens,
        "validation_bits_per_byte": validation["bits_per_byte"],
        "test_bits_per_byte": test["bits_per_byte"],
        "report": str(report_path),
        "checkpoint": str(checkpoint_path),
    }), flush=True)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--corpus-manifest", type=Path, default=None)
    parser.add_argument("--model-manifest", type=Path, default=DEFAULT_MODEL_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=1000, help="atomic checkpoint interval in optimizer steps")
    parser.add_argument(
        "--token-budget",
        type=int,
        required=True,
        help="explicit processed-byte-token budget; choose smoke or pretraining budget deliberately",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--activation-checkpoint-chunk-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.02)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("float32", "bfloat16", "float16"), default="float32")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--anc-newton", action="store_true",
                        help="Experimental ANC Newton forward with serial fallback and tree VJP")
    parser.add_argument("--anc-tree-adjoint", action="store_true",
                        help="ANC only: first-order tree backward within each checkpoint chunk")
    parser.add_argument("--anc-serial-adjoint", action="store_true",
                        help="ANC only: first-order serial backward without dense time-wise Jacobians")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.activation_checkpoint_chunk_size < 1:
        raise ValueError("activation checkpoint chunk size must be positive")
    report = run_training(args)
    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

