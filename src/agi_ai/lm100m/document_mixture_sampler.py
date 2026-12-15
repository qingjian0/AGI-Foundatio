"""Document-bound category sampling with disk-backed, reproducible indexes."""

# ruff: noqa: I001

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

from agi_ai.lm100m.mixture_sampler import CategoryMixtureSampler


DOCUMENT_STATE_VERSION = "agi100m-document-sampler-state-v2"
_DOCUMENT_RECORD = struct.Struct("<QQ")


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_from_manifest(base: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("token manifest document_index must be a non-empty path")
    candidate = Path(value)
    return candidate if candidate.is_absolute() else (base / candidate).resolve()


class DocumentAwareCategoryMixtureSampler(CategoryMixtureSampler):
    """Sample only windows fully contained in one verified source document.

    The encoder's JSONL document index is streamed once per context length into a
    compact pair-of-int64 cache. Sampling then uses mmap-backed rows and does not
    retain Python document objects or cumulative arrays in memory.
    """

    def __init__(
        self,
        manifest_path: Path,
        *,
        seed: int = 17,
        expected_split: str = "train",
        verify_token_sha256: bool = False,
        require_document_index: bool = False,
        require_disk_backed_tokens: bool = False,
    ) -> None:
        super().__init__(
            manifest_path,
            seed=seed,
            expected_split=expected_split,
            verify_token_sha256=verify_token_sha256,
            require_disk_backed_tokens=require_disk_backed_tokens,
        )
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.document_index_hashes: dict[str, str] = {}
        self._window_cache: dict[tuple[str, int], torch.Tensor] = {}
        self._eligible_unique_tokens_cache: dict[tuple[str, int], int] = {}
        self._category_eligible_unique_tokens: dict[str, int] = {}
        self.active_sequence_length: int | None = None
        found = 0
        total = 0

        for category, raw_category in sorted(manifest["categories"].items()):
            for index, shard_spec in enumerate(raw_category["shards"]):
                key = f"{category}:{index}"
                total += 1
                token_manifest_path = Path(shard_spec["token_manifest_path"])
                if not token_manifest_path.is_absolute():
                    token_manifest_path = (self.manifest_path.parent / token_manifest_path).resolve()
                token_metadata = json.loads(token_manifest_path.read_text(encoding="utf-8"))
                raw_index_path = token_metadata.get("document_index")
                raw_index_sha = token_metadata.get("document_index_sha256")
                if raw_index_path is None and raw_index_sha is None:
                    continue
                if raw_index_path is None or not isinstance(raw_index_sha, str) or len(raw_index_sha) != 64:
                    raise ValueError(f"{key} has incomplete document-index metadata")

                index_path = _path_from_manifest(token_manifest_path.parent, raw_index_path)
                if not index_path.is_file():
                    raise FileNotFoundError(f"{key} document index is missing: {index_path}")
                actual_sha = _digest_file(index_path)
                if actual_sha != raw_index_sha:
                    raise ValueError(f"{key} document-index SHA-256 mismatch")
                declared_documents = token_metadata.get("documents")
                if (
                    isinstance(declared_documents, bool)
                    or not isinstance(declared_documents, int)
                    or declared_documents <= 0
                ):
                    raise ValueError(f"{key} token manifest has an invalid document count")

                shard = self.categories[category]["shards"][index]
                shard["document_index_path"] = index_path
                shard["document_index_sha256"] = actual_sha
                shard["document_count"] = declared_documents
                shard["source_id"] = shard_spec["source_id"]
                shard["revision"] = shard_spec["dataset_revision"]
                shard["config"] = shard_spec.get("config") or "default-config"
                shard["declared_license"] = shard_spec["declared_license"]
                shard["category"] = category
                self.document_index_hashes[key] = actual_sha
                found += 1

        if found and found != total:
            raise ValueError("document indexes must be present for every mixture shard or none")
        if require_document_index and found != total:
            raise ValueError("document-aware sampling requires a document index for every shard")
        self.document_aware = found == total

    def _build_document_windows(
        self,
        category: str,
        shard_index: int,
        sequence_length: int,
    ) -> torch.Tensor:
        key = f"{category}:{shard_index}"
        cache_key = (key, sequence_length)
        cached = self._window_cache.get(cache_key)
        if cached is not None:
            return cached

        shard = self.categories[category]["shards"][shard_index]
        index_path: Path = shard["document_index_path"]
        index_sha: str = shard["document_index_sha256"]
        if _digest_file(index_path) != index_sha:
            raise ValueError(f"{key} document index changed after sampler initialization")
        cache_root = Path(tempfile.gettempdir()) / "agi100m-document-window-index"
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_path = cache_root / f"{index_sha[:24]}-len{sequence_length}-v2.i64"
        metadata_path = cache_path.with_suffix(".json")

        cache_valid = False
        if cache_path.is_file() and metadata_path.is_file():
            try:
                cache_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                eligible_documents = cache_metadata.get("eligible_documents")
                eligible_unique_tokens = cache_metadata.get("eligible_unique_tokens")
                cache_sha256 = cache_metadata.get("cache_sha256")
                cache_valid = (
                    cache_metadata.get("schema_version") == DOCUMENT_STATE_VERSION
                    and cache_metadata.get("document_index_sha256") == index_sha
                    and cache_metadata.get("sequence_length") == sequence_length
                    and isinstance(eligible_documents, int)
                    and not isinstance(eligible_documents, bool)
                    and eligible_documents >= 0
                    and isinstance(eligible_unique_tokens, int)
                    and not isinstance(eligible_unique_tokens, bool)
                    and eligible_unique_tokens >= 0
                    and isinstance(cache_sha256, str)
                    and len(cache_sha256) == 64
                    and cache_path.stat().st_size == eligible_documents * _DOCUMENT_RECORD.size
                    and _digest_file(cache_path) == cache_sha256
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError):
                cache_valid = False

        if not cache_valid:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{cache_path.name}.", suffix=".tmp", dir=cache_root
            )
            temporary_path = Path(temporary_name)
            eligible_documents = 0
            eligible_unique_tokens = 0
            previous_end = 0
            documents_seen = 0
            token_count = shard["token_count"]
            try:
                with index_path.open("r", encoding="utf-8") as source, os.fdopen(
                    descriptor, "wb"
                ) as target:
                    for line_number, line in enumerate(source, start=1):
                        if not line.strip():
                            raise ValueError(
                                f"{key} document index contains a blank line at {line_number}"
                            )
                        try:
                            document = json.loads(line)
                        except json.JSONDecodeError as error:
                            raise ValueError(
                                f"{key} document index has invalid JSON at line {line_number}"
                            ) from error
                        if not isinstance(document, dict):
                            raise TypeError(f"{key} document index line {line_number} is not an object")

                        start = document.get("token_start")
                        end = document.get("token_end_exclusive")
                        for value, field in ((start, "token_start"), (end, "token_end_exclusive")):
                            if isinstance(value, bool) or not isinstance(value, int):
                                raise TypeError(
                                    f"{key} document index line {line_number} has invalid {field}"
                                )
                        if start != previous_end or end <= start or end > token_count:
                            raise ValueError(
                                f"{key} document index line {line_number} has a gap, overlap, "
                                "empty span, or out-of-range token boundary"
                            )
                        expected_fields = {
                            "source_id": shard["source_id"],
                            "dataset_revision": shard["revision"],
                            "config": shard["config"],
                            "declared_license": shard["declared_license"],
                            "license_review_status": "verified",
                            "split": self.expected_split,
                            "primary_category": category,
                        }
                        for field, expected in expected_fields.items():
                            if document.get(field) != expected:
                                raise ValueError(
                                    f"{key} document index line {line_number} has mismatched {field}"
                                )
                        declared_index = document.get("document_index")
                        if declared_index is not None and declared_index != documents_seen:
                            raise ValueError(
                                f"{key} document index line {line_number} has a non-sequential index"
                            )

                        if end - start >= sequence_length:
                            target.write(_DOCUMENT_RECORD.pack(start, end))
                            eligible_documents += 1
                            eligible_unique_tokens += end - start
                        previous_end = end
                        documents_seen += 1

                    if documents_seen != shard["document_count"]:
                        raise ValueError(
                            f"{key} document count mismatch: expected {shard['document_count']}, "
                            f"found {documents_seen}"
                        )
                    if previous_end != token_count:
                        raise ValueError(
                            f"{key} document index covers {previous_end} tokens, "
                            f"but shard contains {token_count}"
                        )
                    target.flush()
                    os.fsync(target.fileno())

                os.replace(temporary_path, cache_path)
                metadata_tmp = metadata_path.with_suffix(".json.tmp")
                metadata_tmp.write_text(
                    json.dumps(
                        {
                            "schema_version": DOCUMENT_STATE_VERSION,
                            "document_index_sha256": index_sha,
                            "sequence_length": sequence_length,
                            "eligible_documents": eligible_documents,
                            "eligible_unique_tokens": eligible_unique_tokens,
                            "cache_sha256": _digest_file(cache_path),
                        },
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                os.replace(metadata_tmp, metadata_path)
            finally:
                temporary_path.unlink(missing_ok=True)

        cache_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        document_count = int(cache_metadata["eligible_documents"])
        eligible_unique_tokens = int(cache_metadata["eligible_unique_tokens"])
        if document_count == 0:
            mapped = torch.empty((0, 2), dtype=torch.int64)
        else:
            if sys.byteorder != "little":
                raise RuntimeError("document-index cache currently requires a little-endian host")
            mapped = torch.from_file(
                str(cache_path),
                shared=False,
                size=document_count * 2,
                dtype=torch.int64,
            ).view(document_count, 2)
        self._window_cache[cache_key] = mapped
        self._eligible_unique_tokens_cache[cache_key] = eligible_unique_tokens
        return mapped

    def _category_document_shards(
        self, category: str, sequence_length: int
    ) -> list[tuple[dict[str, Any], torch.Tensor]]:
        eligible = []
        eligible_unique_tokens = 0
        for index, shard in enumerate(self.categories[category]["shards"]):
            documents = self._build_document_windows(category, index, sequence_length)
            eligible_unique_tokens += self._eligible_unique_tokens_cache[
                (f"{category}:{index}", sequence_length)
            ]
            if documents.shape[0]:
                eligible.append((shard, documents))
        self._category_eligible_unique_tokens[category] = eligible_unique_tokens
        return eligible

    def _prepare_sequence(
        self, sequence_length: int
    ) -> dict[str, list[tuple[dict[str, Any], torch.Tensor]]]:
        if (
            self.active_sequence_length is not None
            and self.active_sequence_length != sequence_length
            and any(self.sampled_tokens.values())
        ):
            raise ValueError(
                "sequence_length cannot change after document-mixture sampling has started"
            )
        eligible = {
            name: self._category_document_shards(name, sequence_length)
            for name in self.category_names
        }
        self.unique_tokens = dict(self._category_eligible_unique_tokens)
        self.active_sequence_length = sequence_length
        return eligible

    def sample_batch(
        self,
        batch_size: int,
        sequence_length: int,
        device: torch.device,
        *,
        force_category: str | None = None,
    ) -> tuple[torch.Tensor, list[str]]:
        """Sample document-contained windows; legacy manifests retain legacy sampling."""
        if not self.document_aware:
            return super().sample_batch(
                batch_size, sequence_length, device, force_category=force_category
            )
        if batch_size < 1 or sequence_length < 2:
            raise ValueError("batch_size must be positive and sequence_length must be at least 2")

        sequence_tokens = sequence_length - 1
        eligible_by_category = self._prepare_sequence(sequence_length)
        rows = []
        assignments = []
        for _ in range(batch_size):
            if force_category is not None:
                if force_category not in self.categories:
                    raise ValueError(f"unknown category {force_category!r}")
                if not eligible_by_category[force_category]:
                    raise RuntimeError(
                        f"category {force_category!r} has no document long enough "
                        f"for sequence_length={sequence_length}"
                    )
                if not self._category_available(force_category, sequence_tokens):
                    raise RuntimeError(f"repeat-exposure cap reached for {force_category!r}")
                category = force_category
            else:
                available = [
                    name for name in self.category_names
                    if eligible_by_category[name]
                    and self._category_available(name, sequence_tokens)
                ]
                if not available:
                    raise RuntimeError(
                        "no category has an eligible document and remaining exposure budget"
                    )
                probabilities = torch.tensor(
                    [self.weights[name] for name in available], dtype=torch.float64
                )
                choice = int(torch.multinomial(
                    probabilities, 1, replacement=True, generator=self._generator
                ).item())
                category = available[choice]

            shards = eligible_by_category[category]
            shard_probabilities = torch.tensor(
                [documents.shape[0] for _, documents in shards], dtype=torch.float64
            )
            shard_choice = int(torch.multinomial(
                shard_probabilities, 1, replacement=True, generator=self._generator
            ).item())
            shard, documents = shards[shard_choice]
            document_choice = int(torch.randint(
                0, documents.shape[0], (1,), generator=self._generator
            ).item())
            token_start = int(documents[document_choice, 0].item())
            token_end = int(documents[document_choice, 1].item())
            max_offset = token_end - token_start - sequence_length
            offset = int(torch.randint(
                0, max_offset + 1, (1,), generator=self._generator
            ).item())
            start = token_start + offset
            rows.append(shard["tokens"][start:start + sequence_length].to(dtype=torch.long))
            assignments.append(category)
            self.sampled_tokens[category] += sequence_tokens
            self.sampled_sequences[category] += 1

        return torch.stack(rows).to(device=device), assignments

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["document_sampler_schema_version"] = DOCUMENT_STATE_VERSION
        state["document_aware"] = self.document_aware
        state["document_index_hashes"] = dict(self.document_index_hashes)
        state["document_sequence_length"] = self.active_sequence_length
        state["document_eligible_unique_tokens"] = dict(self.unique_tokens)
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise TypeError("checkpoint document sampler state must be an object")
        if state.get("document_sampler_schema_version") != DOCUMENT_STATE_VERSION:
            raise ValueError("checkpoint has an unsupported document sampler state")
        if state.get("document_aware") is not self.document_aware:
            raise ValueError("checkpoint document sampling mode differs from the current manifest")
        if state.get("document_index_hashes") != self.document_index_hashes:
            raise ValueError("checkpoint document indexes do not match the current mixture")
        sequence_length = state.get("document_sequence_length")
        if sequence_length is not None and (
            isinstance(sequence_length, bool)
            or not isinstance(sequence_length, int)
            or sequence_length < 2
        ):
            raise ValueError("checkpoint document sequence length is invalid")
        saved_unique_tokens = state.get("document_eligible_unique_tokens")
        if not isinstance(saved_unique_tokens, dict) or set(saved_unique_tokens) != set(self.category_names):
            raise ValueError("checkpoint eligible unique-token counts are missing")
        for category, count in saved_unique_tokens.items():
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(
                    f"checkpoint eligible unique-token count for {category!r} is invalid"
                )
        if sequence_length is None:
            expected_unique_tokens = {
                name: self.categories[name]["token_count"] for name in self.category_names
            }
        else:
            self._prepare_sequence(sequence_length)
            expected_unique_tokens = dict(self.unique_tokens)
        if saved_unique_tokens != expected_unique_tokens:
            raise ValueError("checkpoint eligible unique-token counts differ from document indexes")
        super().load_state_dict(state)
        self.active_sequence_length = sequence_length
        self.unique_tokens = dict(saved_unique_tokens)
