"""Minimal, resumable pretraining loop for packed token-ID tensors or mapped raw-int32 corpora.

This is an engineering smoke runner, not a production distributed trainer.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

from agi_ai.lm100m.document_mixture_sampler import (
    DocumentAwareCategoryMixtureSampler as CategoryMixtureSampler,
)
from agi_ai.lm100m.mixture_schedule import apply_due_switches, load_mixture_schedule
from agi_ai.lm100m.model import AGI100MLM, LMConfig
from agi_ai.token_storage import RAW_INT32_FORMAT, load_token_tensor

DOMAIN_VALIDATION_OBSERVATION_SCHEMA = "agi100m-domain-validation-observation-v1"


def _read_domain_validation_observations(
    path: Path, context_sha256: str
) -> list[dict]:
    """Read and validate append-only per-domain validation observations."""
    if not path.is_file():
        return []
    observations = []
    previous_step = -1
    previous_tokens = -1
    expected_categories = None
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(
                    f"validation metrics file has a blank line at {line_number}"
                )
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"validation metrics file has invalid JSON at line {line_number}"
                ) from error
            if not isinstance(item, dict):
                raise TypeError(
                    f"validation metrics line {line_number} must be an object"
                )
            if item.get("schema_version") != DOMAIN_VALIDATION_OBSERVATION_SCHEMA:
                raise ValueError("validation metrics file has an unsupported schema")
            row_context = item.get("context")
            if not isinstance(row_context, dict):
                raise TypeError("validation metrics observation context must be an object")
            row_context_sha = hashlib.sha256(
                json.dumps(row_context, sort_keys=True).encode("utf-8")
            ).hexdigest()
            if item.get("context_sha256") != row_context_sha:
                raise ValueError(
                    f"validation metrics context SHA-256 mismatch at line {line_number}"
                )
            if item.get("context_sha256") != context_sha256:
                raise ValueError(
                    "validation metrics context differs from the current training run"
                )
            step = item.get("step")
            tokens_seen = item.get("tokens_seen")
            if (
                isinstance(step, bool) or not isinstance(step, int) or step < 0
                or isinstance(tokens_seen, bool) or not isinstance(tokens_seen, int)
                or tokens_seen < 0
            ):
                raise ValueError(
                    f"validation metrics line {line_number} has invalid step/tokens_seen"
                )
            if step <= previous_step or tokens_seen < previous_tokens:
                raise ValueError("validation metrics steps/tokens_seen must be monotonic")
            losses = item.get("domain_validation_loss")
            if not isinstance(losses, dict) or not losses:
                raise ValueError(
                    f"validation metrics line {line_number} requires domain_validation_loss"
                )
            categories = set(losses)
            if expected_categories is None:
                expected_categories = categories
            elif categories != expected_categories:
                raise ValueError("validation metrics category sets must remain fixed")
            for category, loss in losses.items():
                if (
                    isinstance(loss, bool) or not isinstance(loss, (int, float))
                    or not math.isfinite(float(loss)) or float(loss) <= 0
                ):
                    raise ValueError(
                        f"validation metrics line {line_number} has invalid loss for {category!r}"
                    )
            if not observations and (step != 0 or tokens_seen != 0):
                raise ValueError("validation metrics must begin with the step-0 baseline")
            observations.append(item)
            previous_step = step
            previous_tokens = tokens_seen
    return observations


def _append_domain_validation_observation(
    path: Path,
    context: dict,
    context_sha256: str,
    step: int,
    tokens_seen: int,
    losses: dict[str, float],
) -> None:
    """Append one deterministic, context-pinned validation observation."""
    observation = {
        "schema_version": DOMAIN_VALIDATION_OBSERVATION_SCHEMA,
        "context": context,
        "context_sha256": context_sha256,
        "step": step,
        "tokens_seen": tokens_seen,
        "domain_validation_loss": {
            name: float(losses[name]) for name in sorted(losses)
        },
    }
    existing = _read_domain_validation_observations(path, context_sha256)
    if existing:
        if set(existing[-1]["domain_validation_loss"]) != set(losses):
            raise ValueError("validation loss categories differ from existing observations")
        for item in existing:
            if item["step"] == step:
                if item == observation:
                    return
                raise ValueError(
                    f"validation metrics already contain a different observation for step {step}"
                )
        if step <= existing[-1]["step"] or tokens_seen < existing[-1]["tokens_seen"]:
            raise ValueError("new validation observation must follow existing observations")
    elif step != 0 or tokens_seen != 0:
        raise ValueError("validation metrics must be initialized with a step-0 baseline")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(observation, sort_keys=True) + chr(10))
        handle.flush()
        os.fsync(handle.fileno())

def make_flat_resume_contract(profile_path, tokenizer_path, train, validation):
    """Bind actual tokenizer/profile bytes and verified flat token stream identities."""
    profile_bytes = profile_path.read_bytes()
    profile = json.loads(profile_bytes)
    if not isinstance(profile, dict) or not profile:
        raise ValueError("flat resume profile must be a non-empty JSON object")
    tokenizer_digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    profile_digest = hashlib.sha256(profile_bytes).hexdigest()

    def bind(metadata, role):
        if metadata is None or metadata.get("split") != role:
            raise ValueError(f"strict flat {role} requires a raw-int32 manifest with the matching split label")
        if metadata.get("tokenizer_sha256") != tokenizer_digest:
            raise ValueError(f"strict flat {role} tokenizer SHA-256 does not match the supplied model")
        declared_profile = metadata.get("tokenizer_profile_sha256")
        if (declared_profile is not None or profile.get("schema_version") == "agi-reversible-sentencepiece-v1") and (
            declared_profile != profile_digest
        ):
            raise ValueError(f"strict flat {role} manifest tokenizer profile SHA-256 mismatch")
        return {
            key: metadata[key]
            for key in ("output_sha256", "tokens", "storage_format", "token_id_min", "token_id_max")
        }

    return {
        "version": 1,
        "profile_sha256": profile_digest,
        "tokenizer_sha256": tokenizer_digest,
        "train": bind(train, "train"),
        "validation": bind(validation, "validation") if validation is not None else None,
    }


def require_matching_flat_resume_contract(saved, current):
    if saved != current:
        raise ValueError("flat resume contract mismatch: tokenizer, profile, or token streams changed")


def state_tensor_sha256(model):
    """Digest canonical names, dtypes, shapes and raw dense state bytes."""
    tensor_hashes = {}
    for name, value in sorted(model.state_dict().items()):
        raw = value.detach().cpu().contiguous()
        metadata = (str(raw.dtype), list(raw.shape))
        digest = hashlib.sha256(json.dumps(metadata, separators=(",", ":")).encode())
        digest.update(bytes(1))
        digest.update(memoryview(raw.numpy()).cast("B"))
        tensor_hashes[name] = digest.hexdigest()
    return hashlib.sha256(
        json.dumps(tensor_hashes, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--tokens", type=Path)
    input_group.add_argument("--mixture-manifest", type=Path)
    mixture_strategy_group = parser.add_mutually_exclusive_group()
    mixture_strategy_group.add_argument("--mixture-plan", type=Path)
    mixture_strategy_group.add_argument("--mixture-schedule", type=Path)
    parser.add_argument("--allow-mixture-schedule-transition", action="store_true")
    parser.add_argument("--tokens-format", choices=("auto", "torch", "raw-int32"), default="auto")
    parser.add_argument("--token-manifest", type=Path)
    parser.add_argument("--verify-token-sha256", action="store_true")
    parser.add_argument("--flat-resume-profile", type=Path, help="Opt in to strict flat resume using a JSON tokenizer profile")
    parser.add_argument("--flat-resume-tokenizer", type=Path, help="Tokenizer model bytes required by the strict flat profile")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--rematerialize-blocks", action="store_true",
                        help="Recompute Transformer blocks in backward (non-reentrant)")
    parser.add_argument("--profile-optimizer-json", type=Path,
                        help="Record synchronized warmed optimizer-step timing and CUDA allocator peaks")
    parser.add_argument("--profile-warmup-steps", type=int, default=2)
    parser.add_argument("--paired-document-contained", action="store_true")
    parser.add_argument("--paired-attention-reset", type=int, choices=(0,128),
                        help="512-token matcher: mask boundary targets in both full(0) and reset(128) arms")
    parser.add_argument("--attention-window", type=int, default=0,
                        help="0 is default full causal attention; positive is local causal history")
    parser.add_argument("--record-initial-state-digest", action="store_true",
                        help="Bind exact live trainer state before the first update")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--total-steps", type=int, default=1000)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    validation_group = parser.add_mutually_exclusive_group()
    validation_group.add_argument("--validation-tokens", type=Path)
    validation_group.add_argument("--validation-mixture-manifest", type=Path)
    parser.add_argument("--validation-tokens-format", choices=("auto", "torch", "raw-int32"), default="auto")
    parser.add_argument("--validation-token-manifest", type=Path)
    parser.add_argument("--eval-interval", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--validation-metrics-output", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--require-document-index", action="store_true")
    parser.add_argument("--require-disk-backed-tokens", action="store_true")
    parser.add_argument("--small-model", action="store_true",
                        help="Use a tiny model for CI/smoke tests.")
    return parser.parse_args()


def train_document_windows(metadata, token_count, length):
    """Consume the native encoder's sidecar; no re-tokenization or copied index."""
    if not metadata or not metadata.get("document_index"):
        raise ValueError("Contained sampling needs a native encoder document index")
    raw = Path(metadata["document_index"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != metadata.get("document_index_sha256"):
        raise ValueError("Contained sampling document index SHA-256 mismatch")
    spans, cumulative, last, seen = [], [], 0, 0
    for i, line in enumerate(raw.splitlines()):
        d = json.loads(line)
        start, stop = d["token_start"], d["token_end_exclusive"]
        if not (d["document_index"] == i and d["split"] == "train" and start == last < stop <= token_count):
            raise ValueError("Contained sampling document index has invalid bounds, ordering or split")
        if (count := stop - start - length + 1) > 0:
            seen += count
            spans.append((i, start, stop))
            cumulative.append(seen)
        last = stop
    if last != token_count or not cumulative:
        raise ValueError("Contained sampling index coverage or context capacity invalid")
    return digest, spans, cumulative


def sample_contained(tokens, count, length, device, rng, spans, cumulative):
    ordinals = torch.randint(cumulative[-1], (count,), generator=rng).tolist()
    evidence, samples = [], []
    for candidate in ordinals:
        slot = bisect_right(cumulative, candidate)
        previous = cumulative[slot - 1] if slot else 0
        doc, start, stop = spans[slot]
        offset = start + candidate - previous
        assert start <= offset and offset + length <= stop
        samples.append(tokens[offset:offset + length])
        evidence.append([doc, offset, start, stop])
    return torch.stack(samples).to(device=device,dtype=torch.long), evidence


def sample_batch(tokens: torch.Tensor, batch_size: int, sequence_length: int,
                 device: torch.device, generator: torch.Generator) -> torch.Tensor:
    """Sample full context windows; the model shifts labels internally by one token."""
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2 for next-token training")
    max_start = tokens.numel() - sequence_length
    if max_start < 0:
        raise ValueError("token corpus must contain at least sequence_length tokens")
    starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)
    offsets = torch.arange(sequence_length)
    rows = tokens[starts[:, None] + offsets[None, :]]
    return rows.to(device=device, dtype=torch.long)


@torch.no_grad()
def evaluate(model: AGI100MLM, tokens: torch.Tensor, batch_size: int,
             sequence_length: int, device: torch.device, batches: int,
             seed: int) -> float:
    generator = torch.Generator().manual_seed(seed)
    model_was_training = model.training
    model.eval()
    losses = []
    for _ in range(batches):
        batch = sample_batch(tokens, batch_size, sequence_length, device, generator)
        losses.append(float(model(batch, labels=batch)["loss"].item()))
    if model_was_training:
        model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def evaluate_mixture(
    model: AGI100MLM,
    sampler: CategoryMixtureSampler,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
    batches: int,
) -> dict[str, float]:
    """Evaluate each category on a fixed, deterministic set of held-out windows."""
    saved_state = sampler.state_dict()
    model_was_training = model.training
    model.eval()
    results = {}
    try:
        for category in sampler.category_names:
            losses = []
            for _ in range(batches):
                batch, _ = sampler.sample_batch(
                    batch_size, sequence_length, device, force_category=category
                )
                losses.append(float(model(batch, labels=batch)["loss"].item()))
            results[category] = sum(losses) / len(losses)
    finally:
        sampler.load_state_dict(saved_state)
        if model_was_training:
            model.train()
    return results


def main() -> None:
    args = parse_args()
    if args.steps <= 0 or args.batch_size <= 0 or args.sequence_length < 2:
        raise ValueError("steps and batch-size must be positive; sequence-length must be >= 2")
    if args.total_steps <= 0 or not 0.0 <= args.warmup_ratio < 1.0:
        raise ValueError("total-steps must be positive and warmup-ratio must be in [0, 1)")
    if args.eval_interval < 0 or args.eval_batches <= 0:
        raise ValueError("eval-interval must be non-negative and eval-batches positive")
    if args.steps > args.total_steps:
        raise ValueError("steps cannot exceed total-steps")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    if args.profile_optimizer_json and not 0 <= args.profile_warmup_steps < args.steps:
        raise ValueError("profile warmup must leave at least one measured segment step")
    profile_rows = []
    paired_reset = args.paired_attention_reset
    if paired_reset is not None and (args.sequence_length != 512 or args.attention_window != 0):
        raise ValueError("Paired reset requires exactly 512 tokens and no window mask")
    paired_window_hashes = []
    paired_contained_windows = []
    document_index_sha = None
    if args.paired_document_contained and (paired_reset is None or args.mixture_manifest is not None):
        raise ValueError('Contained pairing is valid only with the flat reset comparator')
    step_targets = args.batch_size * (args.sequence_length - 1 - (3 if paired_reset is not None else 0))
    strict_flat = args.flat_resume_profile is not None or args.flat_resume_tokenizer is not None
    if strict_flat:
        if args.flat_resume_profile is None or args.flat_resume_tokenizer is None:
            raise ValueError("strict flat resume requires both tokenizer profile and model paths")
        if args.tokens is None or args.validation_mixture_manifest:
            raise ValueError("strict flat resume applies only to flat raw-int32 training")
        args.verify_token_sha256 = True
        args.require_disk_backed_tokens = True

    if (args.mixture_plan or args.mixture_schedule) and not args.mixture_manifest:
        raise ValueError("--mixture-plan and --mixture-schedule require --mixture-manifest")
    if args.allow_mixture_schedule_transition and not args.mixture_schedule:
        raise ValueError("--allow-mixture-schedule-transition requires --mixture-schedule")
    if args.token_manifest and not args.tokens:
        raise ValueError("--token-manifest requires --tokens")
    if args.validation_mixture_manifest and not args.mixture_manifest:
        raise ValueError("--validation-mixture-manifest requires --mixture-manifest")
    if args.validation_token_manifest and not args.validation_tokens:
        raise ValueError("--validation-token-manifest requires --validation-tokens")
    if args.validation_metrics_output and (
        not args.validation_mixture_manifest or args.eval_interval <= 0
    ):
        raise ValueError(
            "--validation-metrics-output requires --validation-mixture-manifest "
            "and a positive --eval-interval"
        )
    if args.require_document_index and not args.mixture_manifest:
        raise ValueError("--require-document-index requires --mixture-manifest")

    mixture_sampler = None
    mixture_plan_sha256 = None
    mixture_schedule = None
    mixture_schedule_sha256 = None
    mixture_schedule_index = 0
    mixture_schedule_transition_history: list[dict[str, Any]] = []
    tokens = None
    token_metadata = None
    if args.mixture_manifest:
        mixture_sampler = CategoryMixtureSampler(
            args.mixture_manifest,
            seed=args.seed,
            expected_split="train",
            require_document_index=args.require_document_index,
            require_disk_backed_tokens=args.require_disk_backed_tokens,
            verify_token_sha256=args.verify_token_sha256,
        )
        if args.mixture_plan:
            plan_content = args.mixture_plan.read_bytes()
            mixture_plan_sha256 = hashlib.sha256(plan_content).hexdigest()
            plan = json.loads(plan_content.decode("utf-8"))
            if not isinstance(plan, dict) or plan.get("status") != (
                "dynamic_sampling_plan_only_not_training_approval"
            ):
                raise ValueError("mixture plan has an unsupported status")
            candidate_weights = plan.get("category_weights")
            if not isinstance(candidate_weights, dict):
                raise ValueError("mixture plan is missing category_weights")
            mixture_sampler.update_weights(candidate_weights, max_l1_change=2.0)
        elif args.mixture_schedule:
            mixture_schedule, mixture_schedule_sha256 = load_mixture_schedule(
                args.mixture_schedule, mixture_sampler
            )
        train_token_min = mixture_sampler.token_id_min
        train_token_max = mixture_sampler.token_id_max
        if train_token_min is None or train_token_max is None:
            raise ValueError("mixture manifest has no token ID bounds")
    else:
        tokens, token_metadata = load_token_tensor(
            args.tokens,
            storage_format=args.tokens_format,
            manifest_path=args.token_manifest,
            verify_sha256=args.verify_token_sha256,
        )
        if tokens.numel() == 0:
            raise ValueError("token corpus must not be empty")
        if args.require_disk_backed_tokens and (
            token_metadata is None or token_metadata.get("storage_format") != RAW_INT32_FORMAT
        ):
            raise ValueError(f"training tokens must use {RAW_INT32_FORMAT} storage")
        if tokens.dtype not in (torch.int16, torch.int32, torch.int64, torch.uint16):
            raise ValueError("token tensor must use an integer dtype")
        train_token_min = (
            int(token_metadata["token_id_min"])
            if token_metadata is not None else int(tokens.min())
        )
        train_token_max = (
            int(token_metadata["token_id_max"])
            if token_metadata is not None else int(tokens.max())
        )

    validation_tokens = None
    validation_metadata = None
    validation_sampler = None
    if args.validation_mixture_manifest:
        validation_sampler = CategoryMixtureSampler(
            args.validation_mixture_manifest,
            seed=args.seed + 1,
            expected_split="validation",
            require_document_index=args.require_document_index,
            require_disk_backed_tokens=args.require_disk_backed_tokens,
            verify_token_sha256=args.verify_token_sha256,
        )
        if validation_sampler.category_names != mixture_sampler.category_names:
            raise ValueError("training and validation mixture categories must match")
        if validation_sampler.tokenizer_sha256 != mixture_sampler.tokenizer_sha256:
            raise ValueError("training and validation mixture tokenizer SHA-256 values must match")
    elif args.validation_tokens:
        validation_tokens, validation_metadata = load_token_tensor(
            args.validation_tokens,
            storage_format=args.validation_tokens_format,
            manifest_path=args.validation_token_manifest,
            verify_sha256=args.verify_token_sha256,
        )
        if validation_tokens.numel() == 0:
            raise ValueError("validation token corpus must not be empty")
        if args.require_disk_backed_tokens and (
            validation_metadata is None or validation_metadata.get("storage_format") != RAW_INT32_FORMAT
        ):
            raise ValueError(f"validation tokens must use {RAW_INT32_FORMAT} storage")
        if validation_tokens.dtype not in (torch.int16, torch.int32, torch.int64, torch.uint16):
            raise ValueError("validation token tensor must use an integer dtype")
        train_tokenizer_sha256 = (
            token_metadata.get("tokenizer_sha256")
            if isinstance(token_metadata, dict) else None
        )
        validation_tokenizer_sha256 = (
            validation_metadata.get("tokenizer_sha256")
            if isinstance(validation_metadata, dict) else None
        )
        if (train_tokenizer_sha256 is not None or validation_tokenizer_sha256 is not None) and (
            not isinstance(train_tokenizer_sha256, str)
            or len(train_tokenizer_sha256) != 64
            or not isinstance(validation_tokenizer_sha256, str)
            or len(validation_tokenizer_sha256) != 64
            or train_tokenizer_sha256 != validation_tokenizer_sha256
        ):
            raise ValueError(
                "training and validation token manifests must share the same tokenizer SHA-256"
            )
    if not strict_flat and any(
        m is not None and m.get("tokenizer_profile_sha256") is not None
        for m in (token_metadata, validation_metadata)
    ):
        raise ValueError("Profiled token streams require explicit strict flat resume arguments")
    flat_resume_contract = (
        make_flat_resume_contract(
            args.flat_resume_profile, args.flat_resume_tokenizer,
            token_metadata, validation_metadata,
        )
        if strict_flat else None
    )
    if args.paired_document_contained:
        if not strict_flat:
            raise ValueError("Contained pairing requires strict token provenance")
        document_index_sha, document_spans, document_cumulative = train_document_windows(
            token_metadata, tokens.numel(), args.sequence_length)
    if args.small_model:
        config = LMConfig(vocab_size=256, max_seq_len=max(args.sequence_length, 8),
                          n_layers=2, hidden_size=32, n_heads=4,
                          ffn_hidden_size=64, dropout=0.0)
    else:
        config = LMConfig(max_seq_len=max(args.sequence_length, 2048))
    if args.sequence_length > config.max_seq_len:
        raise ValueError("sequence-length exceeds model max_seq_len")
    if mixture_sampler is None and tokens.numel() < args.sequence_length:
        raise ValueError("token corpus must contain at least sequence-length tokens")
    if train_token_min < 0 or train_token_max >= config.vocab_size:
        raise ValueError("token IDs fall outside configured vocabulary")

    if validation_tokens is not None:
        if validation_tokens.numel() < args.sequence_length:
            raise ValueError("validation corpus is shorter than sequence-length")
        val_min = (
            int(validation_metadata["token_id_min"])
            if validation_metadata is not None else int(validation_tokens.min())
        )
        val_max = (
            int(validation_metadata["token_id_max"])
            if validation_metadata is not None else int(validation_tokens.max())
        )
        if val_min < 0 or val_max >= config.vocab_size:
            raise ValueError("validation token IDs fall outside configured vocabulary")
    if validation_sampler is not None and (
        validation_sampler.token_id_min is None
        or validation_sampler.token_id_max is None
        or validation_sampler.token_id_min < 0
        or validation_sampler.token_id_max >= config.vocab_size
    ):
        raise ValueError("validation mixture token IDs fall outside configured vocabulary")


    model_config_sha256 = hashlib.sha256(
        json.dumps(config.__dict__, sort_keys=True).encode("utf-8")
    ).hexdigest()
    domain_validation_context = None
    domain_validation_context_sha256 = None
    existing_domain_observations = []
    if args.validation_metrics_output is not None:
        if mixture_sampler is None or validation_sampler is None:
            raise ValueError(
                "domain validation metrics require training and validation mixture manifests"
            )
        domain_validation_context = {
            "training_mixture_manifest_sha256": mixture_sampler.manifest_sha256,
            "validation_mixture_manifest_sha256": validation_sampler.manifest_sha256,
            "tokenizer_sha256": mixture_sampler.tokenizer_sha256,
            "model_config_sha256": model_config_sha256,
            "sequence_length": args.sequence_length,
            "batch_size": args.batch_size,
            "eval_batches": args.eval_batches,
            "validation_seed": args.seed + 1,
        }
        domain_validation_context_sha256 = hashlib.sha256(
            json.dumps(domain_validation_context, sort_keys=True).encode("utf-8")
        ).hexdigest()
        existing_domain_observations = _read_domain_validation_observations(
            args.validation_metrics_output, domain_validation_context_sha256
        )
    remat_policy = 'block-nonreentrant-v1' if args.rematerialize_blocks else 'eager'
    model = AGI100MLM(config, rematerialize_blocks=args.rematerialize_blocks,
                       attention_window=args.attention_window, attention_reset=paired_reset or 0).to(device)
    initial_state_digest = (state_tensor_sha256(model) if args.record_initial_state_digest and not args.resume else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  betas=(0.9, 0.95), weight_decay=0.1)
    warmup_steps = int(args.total_steps * args.warmup_ratio)

    def lr_multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / warmup_steps
        decay_steps = max(1, args.total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
        return 0.5 * (1.0 + torch.cos(torch.tensor(progress * torch.pi)).item())

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    start_step = 0
    tokens_seen = 0
    resume_state = None
    if args.resume:
        state = torch.load(args.checkpoint, map_location=device, weights_only=False)
        resume_state = state
        initial_state_digest = state.get('initial_state_tensor_sha256')
        if bool(initial_state_digest) != args.record_initial_state_digest:
            raise ValueError('checkpoint initial-state provenance policy must match when resuming')
        if state.get('paired_document_index_sha256') != document_index_sha:
            raise ValueError('checkpoint document-contained index must match when resuming')
        if args.paired_document_contained:
            paired_contained_windows = list(state['paired_contained_windows'])
            assert len(paired_contained_windows) == state['step']
        if state.get('paired_attention_reset') != paired_reset:
            raise ValueError('checkpoint paired reset policy must match when resuming')
        if paired_reset is not None:
            paired_window_hashes = list(state['paired_window_hashes'])
            assert len(paired_window_hashes) == state['step']
        if state.get('attention_window',0) != args.attention_window:
            raise ValueError('checkpoint attention window must match when resuming')
        if state.get('rematerialization_policy', 'eager') != remat_policy:
            raise ValueError('checkpoint rematerialization policy must match when resuming')
        require_matching_flat_resume_contract(state.get("flat_resume_contract"), flat_resume_contract)
        saved_metrics_enabled = state.get("domain_validation_metrics_enabled", False)
        if not isinstance(saved_metrics_enabled, bool):
            raise TypeError("checkpoint domain validation metrics flag must be boolean")
        if saved_metrics_enabled != (args.validation_metrics_output is not None):
            raise ValueError(
                "domain validation metrics output must match the checkpoint when resuming"
            )
        if state.get("domain_validation_metrics_context_sha256") != domain_validation_context_sha256:
            raise ValueError(
                "domain validation metrics context must match the checkpoint when resuming"
            )
        saved_disk_requirement = state.get("training_disk_backed_tokens_required", False)
        if not isinstance(saved_disk_requirement, bool):
            raise TypeError("checkpoint disk-backed token requirement must be boolean")
        if saved_disk_requirement != args.require_disk_backed_tokens:
            raise ValueError(
                "disk-backed token requirement must match the checkpoint when resuming"
            )
        expected_document_mode = (
            "document-contained"
            if mixture_sampler is not None and mixture_sampler.document_aware
            else (
                "legacy-shard-window"
                if mixture_sampler is not None
                else "flat-token-window"
            )
        )
        saved_document_mode = state.get("training_document_sampling_mode")
        if saved_document_mode is not None and saved_document_mode != expected_document_mode:
            raise ValueError("document sampling mode must match the checkpoint when resuming")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if int(state.get("total_steps", args.total_steps)) != args.total_steps:
            raise ValueError("total-steps must match the checkpoint when resuming")
        start_step = int(state["step"])
        tokens_seen = int(state.get("tokens_seen", 0))
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        elif start_step:
            raise ValueError("checkpoint lacks scheduler state; restart from a scheduler-aware checkpoint")
        torch.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_state" in state:
            torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda_rng_state"]])
        saved_sampler = state.get("mixture_sampler")
        if mixture_sampler is not None:
            if not isinstance(saved_sampler, dict):
                raise ValueError("checkpoint lacks category mixture sampler state")
            mixture_sampler.load_state_dict(saved_sampler)
        elif saved_sampler is not None:
            raise ValueError("checkpoint was created with a category mixture manifest")
        if state.get("mixture_plan_sha256") != mixture_plan_sha256:
            raise ValueError("mixture plan must match the checkpoint when resuming")
        saved_schedule_index = state.get("mixture_schedule_index", 0)
        if (
            isinstance(saved_schedule_index, bool)
            or not isinstance(saved_schedule_index, int)
            or saved_schedule_index < 0
            or (mixture_schedule is not None and saved_schedule_index > len(mixture_schedule))
            or (mixture_schedule is None and saved_schedule_index != 0)
        ):
            raise ValueError("checkpoint mixture schedule index is invalid")

        saved_schedule_sha256 = state.get("mixture_schedule_sha256")
        saved_applied_prefix = state.get("mixture_schedule_applied_prefix")
        saved_transition_history = state.get("mixture_schedule_transition_history", [])
        if not isinstance(saved_transition_history, list) or any(
            not isinstance(event, dict) for event in saved_transition_history
        ):
            raise ValueError("checkpoint mixture schedule transition history is invalid")
        mixture_schedule_transition_history = list(saved_transition_history)

        if saved_schedule_sha256 != mixture_schedule_sha256:
            if not args.allow_mixture_schedule_transition:
                raise ValueError(
                    "mixture schedule must match the checkpoint when resuming; "
                    "use --allow-mixture-schedule-transition for a future-only handoff"
                )
            if mixture_schedule is None or saved_schedule_sha256 is None:
                raise ValueError(
                    "schedule transition requires a previous and a replacement schedule"
                )
            if (
                not isinstance(saved_applied_prefix, list)
                or len(saved_applied_prefix) != saved_schedule_index
                or saved_applied_prefix != mixture_schedule[:saved_schedule_index]
            ):
                raise ValueError(
                    "replacement schedule must preserve every previously applied switch point"
                )
            next_threshold = (
                mixture_schedule[saved_schedule_index]["at_tokens"]
                if saved_schedule_index < len(mixture_schedule)
                else None
            )
            if next_threshold is not None and next_threshold <= tokens_seen:
                raise ValueError(
                    "replacement schedule's first new switch point must be after tokens_seen"
                )
            mixture_schedule_transition_history.append({
                "from_schedule_sha256": saved_schedule_sha256,
                "to_schedule_sha256": mixture_schedule_sha256,
                "at_tokens_seen": tokens_seen,
                "applied_prefix_length": saved_schedule_index,
                "first_new_switch_at_tokens": next_threshold,
            })
        elif mixture_schedule is not None and saved_applied_prefix is not None and (
            not isinstance(saved_applied_prefix, list)
            or saved_applied_prefix != mixture_schedule[:saved_schedule_index]
        ):
            raise ValueError(
                "checkpoint applied schedule prefix differs from the loaded schedule"
            )
        mixture_schedule_index = saved_schedule_index
        expected_validation_sha = (
            validation_sampler.manifest_sha256 if validation_sampler is not None else None
        )
        if state.get("validation_mixture_manifest_sha256") != expected_validation_sha:
            raise ValueError("validation mixture manifest must match the checkpoint")
        if args.validation_metrics_output is not None:
            if not existing_domain_observations or existing_domain_observations[0]["step"] != 0:
                raise ValueError(
                    "resuming domain validation metrics requires the original step-0 baseline file"
                )
            if existing_domain_observations[-1]["step"] > start_step:
                raise ValueError(
                    "validation metrics contain observations beyond the resumed checkpoint"
                )

    generator = torch.Generator().manual_seed(args.seed)
    if (
        resume_state is not None
        and mixture_sampler is None
        and resume_state.get("batch_rng_state") is not None
    ):
        # map_location=device may have moved this CPU generator state to CUDA.
        generator.set_state(resume_state["batch_rng_state"].cpu())
    if start_step + args.steps > args.total_steps:
        raise ValueError("requested steps would exceed total-steps")
    if mixture_schedule is not None:
        mixture_schedule_index, applied = apply_due_switches(
            mixture_schedule, mixture_schedule_index, tokens_seen, mixture_sampler
        )
        for event in applied:
            print(
                f"mixture_switch at_tokens={event['at_tokens']} "
                f"tokens_seen={event['tokens_seen']} "
                f"weights={json.dumps(event['category_weights'], sort_keys=True)}"
            )
    if args.validation_metrics_output is not None and start_step == 0:
        baseline_losses = evaluate_mixture(
            model, validation_sampler, args.batch_size,
            args.sequence_length, device, args.eval_batches
        )
        _append_domain_validation_observation(
            args.validation_metrics_output,
            domain_validation_context,
            domain_validation_context_sha256,
            0,
            0,
            baseline_losses,
        )
        print(
            "validation_step=0 "
            f"domain_validation_loss={json.dumps(baseline_losses, sort_keys=True)}"
        )
    elif args.validation_metrics_output is not None and not existing_domain_observations:
        raise ValueError(
            "domain validation metrics require the original step-0 baseline file"
        )
    model.train()
    for step in range(start_step, start_step + args.steps):
        if mixture_sampler is not None:
            batch, _ = mixture_sampler.sample_batch(
                args.batch_size, args.sequence_length, device
            )
        elif args.paired_document_contained:
            batch, positions = sample_contained(tokens, args.batch_size, args.sequence_length,
                                                device, generator, document_spans, document_cumulative)
            paired_contained_windows.append(positions)
        else:
            batch = sample_batch(tokens, args.batch_size, args.sequence_length,
                                 device, generator)
        measuring = bool(args.profile_optimizer_json and step-start_step >= args.profile_warmup_steps)
        if measuring:
            before_allocated = None
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                before_allocated = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            step_timer = time.perf_counter()
        labels = batch
        if paired_reset is not None:
            labels = batch.clone()
            labels[:, 128::128] = -100
            assert int(labels[:, 1:].ne(-100).sum()) == step_targets
            paired_window_hashes.append(hashlib.sha256(json.dumps(batch.tolist(),separators=(',',':')).encode()).hexdigest())
        optimizer.zero_grad(set_to_none=True)
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=use_bf16):
            # AGI100MLM.forward aligns logits[:-1] with labels[1:] internally.
            output = model(batch, labels=labels)
            loss = output["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        grad_norm = clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite gradient norm at step {step}")
        optimizer.step()
        scheduler.step()
        if measuring:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - step_timer
            profile_rows.append({
                "step": step+1, "seconds": elapsed,
                "targets": step_targets,
                "allocated_before_bytes": before_allocated,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
            })
        tokens_seen += step_targets
        if mixture_schedule is not None:
            mixture_schedule_index, applied = apply_due_switches(
                mixture_schedule, mixture_schedule_index, tokens_seen, mixture_sampler
            )
            for event in applied:
                print(
                    f"mixture_switch at_tokens={event['at_tokens']} "
                    f"tokens_seen={event['tokens_seen']} "
                    f"weights={json.dumps(event['category_weights'], sort_keys=True)}"
                )
        lr = optimizer.param_groups[0]["lr"]
        print(f"step={step + 1} loss={loss.item():.6f} grad_norm={float(grad_norm):.4f} lr={lr:.8g} tokens_seen={tokens_seen}")
        if args.eval_interval and (step + 1) % args.eval_interval == 0:
            if validation_sampler is not None:
                val_losses = evaluate_mixture(
                    model, validation_sampler, args.batch_size,
                    args.sequence_length, device, args.eval_batches
                )
                print(
                    f"validation_step={step + 1} "
                    f"domain_validation_loss={json.dumps(val_losses, sort_keys=True)}"
                )
                if args.validation_metrics_output is not None:
                    _append_domain_validation_observation(
                        args.validation_metrics_output,
                        domain_validation_context,
                        domain_validation_context_sha256,
                        step + 1,
                        tokens_seen,
                        val_losses,
                    )
            elif validation_tokens is not None:
                val_loss = evaluate(model, validation_tokens, args.batch_size,
                                    args.sequence_length, device, args.eval_batches,
                                    args.seed + 1)
                print(f"validation_step={step + 1} validation_loss={val_loss:.6f}")

    if args.profile_optimizer_json:
        report = {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_runtime": torch.version.cuda if device.type == "cuda" else None,
            "torch": str(torch.__version__),
            "bf16_autocast": bool(device.type == "cuda" and torch.cuda.is_bf16_supported()),
            "policy": remat_policy, "resume": args.resume, "segment_start": start_step,
            "batch": args.batch_size, "sequence": args.sequence_length,
            "warmup_steps": args.profile_warmup_steps, "rows": profile_rows,
            "targets_per_second": sum(r["targets"] for r in profile_rows) / sum(r["seconds"] for r in profile_rows),
            "scope": "serial synchronized optimizer step (zero_grad to scheduler), excludes input sampling, evaluation and checkpoint; CUDA allocator only",
        }
        args.profile_optimizer_json.write_text(json.dumps(report,indent=2)+"\n")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "flat_resume_contract": flat_resume_contract,
        "rematerialization_policy": remat_policy,
        "attention_window": args.attention_window,
        "initial_state_tensor_sha256": initial_state_digest,
        "paired_attention_reset": paired_reset,
        "paired_window_hashes": paired_window_hashes if paired_reset is not None else None,
        "paired_document_index_sha256": document_index_sha,
        "paired_contained_windows": paired_contained_windows if args.paired_document_contained else None,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": start_step + args.steps,
        "total_steps": args.total_steps,
        "tokens_seen": tokens_seen,
        "scheduler": scheduler.state_dict(),
        "config": config.__dict__,
        "seed": args.seed,
        "training_disk_backed_tokens_required": args.require_disk_backed_tokens,
        "domain_validation_metrics_enabled": args.validation_metrics_output is not None,
        "domain_validation_metrics_context_sha256": domain_validation_context_sha256,
        "training_document_sampling_mode": (
            "document-contained" if mixture_sampler is not None and mixture_sampler.document_aware else (
                "legacy-shard-window" if mixture_sampler is not None else "flat-token-window"
            )
        ),
        "training_token_storage_format": (
            token_metadata.get("storage_format")
            if token_metadata is not None else (
                "category-mixture" if mixture_sampler is not None else "torch"
            )
        ),
        "training_token_manifest_sha256": (
            hashlib.sha256(args.token_manifest.read_bytes()).hexdigest()
            if token_metadata is not None and args.token_manifest else None
        ),
        "mixture_sampler": (
            mixture_sampler.state_dict() if mixture_sampler is not None else None
        ),
        "mixture_manifest_sha256": (
            mixture_sampler.manifest_sha256 if mixture_sampler is not None else None
        ),
        "mixture_plan_sha256": mixture_plan_sha256,
        "mixture_schedule_sha256": mixture_schedule_sha256,
        "mixture_schedule_index": mixture_schedule_index,
        "mixture_schedule_applied_prefix": (
            [dict(point) for point in mixture_schedule[:mixture_schedule_index]]
            if mixture_schedule is not None else []
        ),
        "mixture_schedule_transition_history": mixture_schedule_transition_history,
        "validation_mixture_manifest_sha256": (
            validation_sampler.manifest_sha256 if validation_sampler is not None else None
        ),
        "mixture_metrics": (
            mixture_sampler.metrics() if mixture_sampler is not None else None
        ),
        "torch_rng_state": torch.get_rng_state(),
        "batch_rng_state": (
            generator.get_state() if mixture_sampler is None else None
        ),
    }
    if device.type == "cuda":
        state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(state, args.checkpoint)


if __name__ == "__main__":
    main()
