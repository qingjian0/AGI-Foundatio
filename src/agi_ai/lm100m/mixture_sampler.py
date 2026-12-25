"""Deterministic, provenance-gated category sampler for AGI-100M pretraining."""

# ruff: noqa: I001

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from ..token_storage import RAW_INT32_FORMAT, load_token_tensor


SCHEMA_VERSION = "agi100m-category-mixture-manifest-v1"
STATE_VERSION = "agi100m-category-sampler-state-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return result


def _resolve(base: Path, raw_path: Any, field: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"{field} must be a non-empty path")
    path = Path(raw_path)
    return path if path.is_absolute() else (base / path).resolve()


class CategoryMixtureSampler:
    """Sample token windows by category and source with reproducible checkpoint state.

    The manifest is deliberately strict: every shard must point to a train-only
    token manifest and a source-register entry whose exact revision/config/license
    was marked verified by a named reviewer.
    """

    def __init__(
        self,
        manifest_path: Path,
        *,
        seed: int = 17,
        expected_split: str = "train",
        verify_token_sha256: bool = False,
        require_disk_backed_tokens: bool = False,
    ) -> None:
        if expected_split not in {"train", "validation", "test"}:
            raise ValueError("expected_split must be train, validation, or test")
        self.manifest_path = Path(manifest_path).resolve()
        if not self.manifest_path.is_file():
            raise FileNotFoundError(self.manifest_path)
        self.manifest_sha256 = _sha256(self.manifest_path)
        self.expected_split = expected_split
        self.verify_token_sha256 = verify_token_sha256
        self.require_disk_backed_tokens = require_disk_backed_tokens

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"mixture manifest must use schema_version {SCHEMA_VERSION!r}")
        tokenizer_sha256 = manifest.get("tokenizer_sha256")
        if not isinstance(tokenizer_sha256, str) or len(tokenizer_sha256) != 64:
            raise ValueError("mixture manifest requires a 64-character tokenizer_sha256")
        self.tokenizer_sha256 = tokenizer_sha256

        review_spec = manifest.get("source_review_register")
        if not isinstance(review_spec, dict):
            raise TypeError("mixture manifest requires source_review_register metadata")
        review_path = _resolve(
            self.manifest_path.parent, review_spec.get("path"), "source_review_register.path"
        )
        expected_review_sha = review_spec.get("sha256")
        if not isinstance(expected_review_sha, str) or len(expected_review_sha) != 64:
            raise ValueError("source review register requires a 64-character sha256")
        if _sha256(review_path) != expected_review_sha:
            raise ValueError("source review register SHA-256 does not match the mixture manifest")
        review_register = json.loads(review_path.read_text(encoding="utf-8"))
        if not isinstance(review_register, dict) or not review_register:
            raise ValueError("source review register must be a non-empty object")

        categories = manifest.get("categories")
        if not isinstance(categories, dict) or not categories:
            raise ValueError("mixture manifest requires non-empty categories")
        self.categories: dict[str, dict[str, Any]] = {}
        self.weights: dict[str, float] = {}
        self.min_weights: dict[str, float] = {}
        self.sampled_tokens: dict[str, int] = {}
        self.sampled_sequences: dict[str, int] = {}
        self.unique_tokens: dict[str, int] = {}
        self.max_exposure: dict[str, float | None] = {}
        self._generator = torch.Generator(device="cpu").manual_seed(seed)
        self.token_id_min: int | None = None
        self.token_id_max: int | None = None

        for category, raw_category in sorted(categories.items()):
            if not isinstance(category, str) or not category:
                raise ValueError("category names must be non-empty strings")
            if not isinstance(raw_category, dict):
                raise TypeError(f"category {category!r} must be an object")
            weight = _finite_number(raw_category.get("weight"), f"{category}.weight")
            if weight <= 0:
                raise ValueError(f"{category}.weight must be positive")
            floor = _finite_number(raw_category.get("min_weight", 0.0), f"{category}.min_weight")
            if floor >= 1:
                raise ValueError(f"{category}.min_weight must be below 1")
            cap_raw = raw_category.get("max_exposure")
            cap = None if cap_raw is None else _finite_number(
                cap_raw, f"{category}.max_exposure"
            )
            if cap is not None and cap <= 0:
                raise ValueError(f"{category}.max_exposure must be positive")

            shard_specs = raw_category.get("shards")
            if not isinstance(shard_specs, list) or not shard_specs:
                raise ValueError(f"{category} requires at least one shard")
            loaded_shards = []
            category_token_count = 0

            for index, shard_spec in enumerate(shard_specs):
                field = f"{category}.shards[{index}]"
                if not isinstance(shard_spec, dict):
                    raise TypeError(f"{field} must be an object")
                source_id = shard_spec.get("source_id")
                revision = shard_spec.get("dataset_revision")
                config = shard_spec.get("config") or "default-config"
                declared_license = shard_spec.get("declared_license")
                split = shard_spec.get("split", expected_split)
                if split != expected_split:
                    raise ValueError(f"{field} split must be {expected_split!r}")
                if not all(isinstance(value, str) and value for value in (
                    source_id, revision, config, declared_license
                )):
                    raise ValueError(
                        f"{field} requires source_id, dataset_revision, config, "
                        "and declared_license"
                    )

                review = review_register.get(source_id)
                if not isinstance(review, dict):
                    raise TypeError(f"{field} source_id {source_id!r} is absent from review register")
                if review.get("license_review_status") != "verified":
                    raise ValueError(f"{field} source {source_id!r} is not rights-verified")
                if not isinstance(review.get("reviewed_by"), str) or not review["reviewed_by"].strip():
                    raise ValueError(f"{field} source {source_id!r} lacks a named reviewer")
                if review.get("dataset_revision") != revision:
                    raise ValueError(f"{field} dataset revision differs from the reviewed revision")
                if config not in review.get("configs", []):
                    raise ValueError(f"{field} config is not included in the reviewed source entry")
                if review.get("license") != declared_license:
                    raise ValueError(f"{field} declared license differs from the reviewed license")

                token_path = _resolve(
                    self.manifest_path.parent, shard_spec.get("tokens_path"),
                    f"{field}.tokens_path"
                )
                token_manifest_path = _resolve(
                    self.manifest_path.parent, shard_spec.get("token_manifest_path"),
                    f"{field}.token_manifest_path"
                )
                if not token_path.is_file() or not token_manifest_path.is_file():
                    raise FileNotFoundError(f"{field} token file or token manifest is missing")
                token_manifest_sha = shard_spec.get("token_manifest_sha256")
                if not isinstance(token_manifest_sha, str) or len(token_manifest_sha) != 64:
                    raise ValueError(f"{field} requires token_manifest_sha256")
                if _sha256(token_manifest_path) != token_manifest_sha:
                    raise ValueError(f"{field} token manifest SHA-256 mismatch")

                token_metadata = json.loads(token_manifest_path.read_text(encoding="utf-8"))
                if not isinstance(token_metadata, dict):
                    raise TypeError(f"{field} token manifest must be an object")
                if token_metadata.get("split") != expected_split:
                    raise ValueError(f"{field} token file is not encoded from the expected split")
                if require_disk_backed_tokens and token_metadata.get("storage_format") != RAW_INT32_FORMAT:
                    raise ValueError(
                        f"{field} must use {RAW_INT32_FORMAT} storage for disk-backed training"
                    )
                if token_metadata.get("tokenizer_sha256") != tokenizer_sha256:
                    raise ValueError(f"{field} tokenizer SHA-256 differs from the mixture manifest")
                if not isinstance(token_metadata.get("output_sha256"), str):
                    raise TypeError(f"{field} token manifest lacks output_sha256")
                if verify_token_sha256 and _sha256(token_path) != token_metadata["output_sha256"]:
                    raise ValueError(f"{field} token file SHA-256 mismatch")

                storage_format = shard_spec.get("storage_format", "auto")
                tokens, loaded_metadata = load_token_tensor(
                    token_path,
                    storage_format=storage_format,
                    manifest_path=token_manifest_path,
                    verify_sha256=verify_token_sha256,
                )
                if tokens.ndim != 1 or tokens.numel() < 2:
                    raise ValueError(f"{field} must contain at least two token IDs")
                declared_tokens = token_metadata.get("tokens")
                if isinstance(declared_tokens, bool) or declared_tokens != tokens.numel():
                    raise ValueError(f"{field} token count does not match its token manifest")
                minimum = token_metadata.get("token_id_min")
                maximum = token_metadata.get("token_id_max")
                if (
                    isinstance(minimum, bool) or not isinstance(minimum, int)
                    or isinstance(maximum, bool) or not isinstance(maximum, int)
                    or minimum < 0 or maximum < minimum
                ):
                    raise ValueError(f"{field} token manifest has invalid token ID bounds")
                if loaded_metadata is not None and loaded_metadata.get("tokens") != tokens.numel():
                    raise ValueError(f"{field} loaded token metadata disagrees with token count")

                category_token_count += int(tokens.numel())
                self.token_id_min = minimum if self.token_id_min is None else min(
                    self.token_id_min, minimum
                )
                self.token_id_max = maximum if self.token_id_max is None else max(
                    self.token_id_max, maximum
                )
                loaded_shards.append({
                    "tokens": tokens,
                    "source_id": source_id,
                    "revision": revision,
                    "token_count": int(tokens.numel()),
                })

            if category_token_count <= 0:
                raise ValueError(f"{category} has no eligible training tokens")
            self.categories[category] = {
                "shards": loaded_shards,
                "token_count": category_token_count,
            }
            self.weights[category] = weight
            self.min_weights[category] = floor
            self.sampled_tokens[category] = 0
            self.sampled_sequences[category] = 0
            self.unique_tokens[category] = category_token_count
            self.max_exposure[category] = cap

        weight_total = sum(self.weights.values())
        self.weights = {name: value / weight_total for name, value in self.weights.items()}
        if sum(self.min_weights.values()) > 1.0 + 1e-9:
            raise ValueError("category min_weight floors sum to more than one")
        for category, floor in self.min_weights.items():
            if self.weights[category] + 1e-9 < floor:
                raise ValueError(f"initial weight for {category!r} is below its min_weight floor")

    @property
    def category_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.categories))

    def update_weights(
        self, candidate: dict[str, float], *, max_l1_change: float = 0.10
    ) -> dict[str, float]:
        """Apply a candidate mixture with a bounded total-variation update."""
        if set(candidate) != set(self.categories):
            raise ValueError("candidate weights must contain exactly the manifest categories")
        bound = _finite_number(max_l1_change, "max_l1_change")
        if bound <= 0 or bound > 2:
            raise ValueError("max_l1_change must be in (0, 2]")
        values = {
            name: _finite_number(candidate[name], f"candidate.{name}")
            for name in self.category_names
        }
        total = sum(values.values())
        if total <= 0:
            raise ValueError("candidate weights must sum to a positive value")
        normalized = {name: value / total for name, value in values.items()}
        for name, floor in self.min_weights.items():
            if normalized[name] + 1e-9 < floor:
                raise ValueError(f"candidate weight for {name!r} is below its min_weight floor")
        l1 = sum(abs(normalized[name] - self.weights[name]) for name in self.category_names)
        scale = min(1.0, bound / l1) if l1 else 1.0
        updated = {
            name: self.weights[name] + scale * (normalized[name] - self.weights[name])
            for name in self.category_names
        }
        self.weights = updated
        return dict(self.weights)

    def _category_available(self, category: str, sequence_tokens: int) -> bool:
        cap = self.max_exposure[category]
        if cap is None:
            return True
        limit = cap * self.unique_tokens[category]
        return self.sampled_tokens[category] + sequence_tokens <= limit + 1e-9

    def sample_batch(
        self,
        batch_size: int,
        sequence_length: int,
        device: torch.device,
        *,
        force_category: str | None = None,
    ) -> tuple[torch.Tensor, list[str]]:
        """Return a batch and its per-row category labels."""
        if batch_size < 1 or sequence_length < 2:
            raise ValueError("batch_size must be positive and sequence_length must be at least 2")
        sequence_tokens = sequence_length - 1
        rows = []
        assignments = []
        for _ in range(batch_size):
            if force_category is not None:
                if force_category not in self.categories:
                    raise ValueError(f"unknown category {force_category!r}")
                if not self._category_available(force_category, sequence_tokens):
                    raise RuntimeError(f"repeat-exposure cap reached for {force_category!r}")
                category = force_category
            else:
                available = [
                    name for name in self.category_names
                    if self._category_available(name, sequence_tokens)
                ]
                if not available:
                    raise RuntimeError("all categories reached their configured exposure caps")
                probabilities = torch.tensor(
                    [self.weights[name] for name in available], dtype=torch.float64
                )
                if probabilities.sum().item() <= 0:
                    raise RuntimeError("available categories have zero total mixture weight")
                choice = int(torch.multinomial(
                    probabilities, 1, replacement=True, generator=self._generator
                ).item())
                category = available[choice]

            shards = self.categories[category]["shards"]
            shard_windows = [
                max(1, shard["token_count"] - sequence_length + 1) for shard in shards
            ]
            shard_probabilities = torch.tensor(shard_windows, dtype=torch.float64)
            shard_index = int(torch.multinomial(
                shard_probabilities, 1, replacement=True, generator=self._generator
            ).item())
            tokens = shards[shard_index]["tokens"]
            max_start = tokens.numel() - sequence_length
            if max_start < 0:
                raise ValueError(
                    f"{category} shard has fewer than {sequence_length} tokens"
                )
            start = int(torch.randint(
                0, max_start + 1, (1,), generator=self._generator
            ).item())
            rows.append(tokens[start:start + sequence_length].to(dtype=torch.long))
            assignments.append(category)
            self.sampled_tokens[category] += sequence_tokens
            self.sampled_sequences[category] += 1

        return torch.stack(rows).to(device=device), assignments

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": STATE_VERSION,
            "manifest_sha256": self.manifest_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "expected_split": self.expected_split,
            "category_names": list(self.category_names),
            "weights": dict(self.weights),
            "sampled_tokens": dict(self.sampled_tokens),
            "sampled_sequences": dict(self.sampled_sequences),
            "generator_state": self._generator.get_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("schema_version") != STATE_VERSION:
            raise ValueError("checkpoint has an unsupported category sampler state")
        if state.get("manifest_sha256") != self.manifest_sha256:
            raise ValueError("checkpoint mixture manifest does not match the current manifest")
        if state.get("tokenizer_sha256") != self.tokenizer_sha256:
            raise ValueError("checkpoint tokenizer does not match the current mixture")
        if state.get("expected_split") != self.expected_split:
            raise ValueError("checkpoint mixture split does not match the current sampler")
        if state.get("category_names") != list(self.category_names):
            raise ValueError("checkpoint category set does not match the current sampler")
        restored_weights = state.get("weights")
        if not isinstance(restored_weights, dict) or set(restored_weights) != set(self.categories):
            raise ValueError("checkpoint mixture weights are invalid")
        weights = {
            name: _finite_number(restored_weights[name], f"checkpoint.weights.{name}")
            for name in self.category_names
        }
        if abs(sum(weights.values()) - 1.0) > 1e-6:
            raise ValueError("checkpoint mixture weights must sum to one")
        for name, floor in self.min_weights.items():
            if weights[name] + 1e-9 < floor:
                raise ValueError(f"checkpoint weight for {name!r} is below its floor")

        counters = state.get("sampled_tokens")
        sequences = state.get("sampled_sequences")
        if not isinstance(counters, dict) or not isinstance(sequences, dict):
            raise TypeError("checkpoint sampler counters are missing")
        for name in self.category_names:
            for values, label in ((counters, "sampled_tokens"), (sequences, "sampled_sequences")):
                value = values.get(name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"checkpoint {label}.{name} is invalid")
        generator_state = state.get("generator_state")
        if not isinstance(generator_state, torch.Tensor):
            raise TypeError("checkpoint sampler generator state is missing")
        self._generator.set_state(generator_state.cpu())
        self.weights = weights
        self.sampled_tokens = {name: int(counters[name]) for name in self.category_names}
        self.sampled_sequences = {name: int(sequences[name]) for name in self.category_names}

    def metrics(self) -> dict[str, dict[str, float | int]]:
        return {
            name: {
                "weight": self.weights[name],
                "sampled_tokens": self.sampled_tokens[name],
                "sampled_sequences": self.sampled_sequences[name],
                "unique_tokens": self.unique_tokens[name],
                "exposure": (
                    self.sampled_tokens[name] / self.unique_tokens[name]
                    if self.unique_tokens[name] > 0 else 0.0
                ),
            }
            for name in self.category_names
        }
