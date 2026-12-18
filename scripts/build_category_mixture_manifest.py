"""Build a sampler-ready category mixture manifest from encoded shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from agi_ai.token_storage import RAW_INT32_FORMAT

SCHEMA = "agi100m-category-mixture-manifest-v1"
SPLITS = {"train", "validation", "test"}


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file, streaming large shards."""
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(base: Path, value: Any, field: str) -> Path:
    """Resolve an absolute or manifest-relative path."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty path")
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def require_object(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{field} must be an object")
    return value


def require_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def require_positive_integer(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def require_sha256(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def build_category_mixture_manifest(
    *,
    mixture_config: dict[str, Any],
    source_register: dict[str, Any],
    source_register_path: Path,
    tokenizer_path: Path,
    shard_map: dict[str, Any],
    shard_map_path: Path,
    split: str,
) -> dict[str, Any]:
    """Validate source, tokenizer, token-shard, and document-index provenance."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {sorted(SPLITS)}")

    mixture_config = require_object(mixture_config, "mixture_config")
    source_register = require_object(source_register, "source_register")
    shard_map = require_object(shard_map, "shard_map")
    source_register_path = Path(source_register_path).resolve()
    shard_map_path = Path(shard_map_path).resolve()
    tokenizer_path = Path(tokenizer_path).resolve()

    register_on_disk = json.loads(source_register_path.read_text(encoding="utf-8"))
    if register_on_disk != source_register:
        raise ValueError("source_register content differs from source_register_path")
    shard_map_on_disk = json.loads(shard_map_path.read_text(encoding="utf-8"))
    if shard_map_on_disk != shard_map:
        raise ValueError("shard_map content differs from shard_map_path")

    categories = mixture_config.get("categories")
    if not isinstance(categories, list) or not categories:
        raise ValueError("mixture config requires a non-empty categories list")

    category_ids = []
    for index, raw_category in enumerate(categories):
        category = require_object(raw_category, f"categories[{index}]")
        category_ids.append(require_string(category.get("id"), f"categories[{index}].id"))
    if len(set(category_ids)) != len(category_ids):
        raise ValueError("mixture category IDs must be unique")
    if set(shard_map) != set(category_ids):
        raise ValueError("shard map categories must exactly match mixture config categories")

    tokenizer_sha256 = sha256_file(tokenizer_path)
    output: dict[str, Any] = {}

    for category in categories:
        name = category["id"]
        source_id = require_string(category.get("source"), f"{name}.source")
        revision = require_string(category.get("revision"), f"{name}.revision")
        config = require_string(category.get("config") or "default-config", f"{name}.config")
        weight = category.get("weight")
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(float(weight))
            or weight <= 0
        ):
            raise ValueError(f"{name} weight must be finite and positive")

        max_exposure = category.get("max_exposure")
        if max_exposure is not None and (
            isinstance(max_exposure, bool)
            or not isinstance(max_exposure, (int, float))
            or not math.isfinite(float(max_exposure))
            or max_exposure <= 0
        ):
            raise ValueError(f"{name} max_exposure must be finite and positive")

        review = source_register.get(source_id)
        if not isinstance(review, dict):
            raise TypeError(f"{name} source {source_id!r} must map to an object in source register")
        if review.get("license_review_status") != "verified":
            raise ValueError(f"{name} source {source_id!r} is not rights-verified")
        license_name = require_string(review.get("license"), f"{name}.license")
        require_string(review.get("reviewed_by"), f"{name}.reviewed_by")
        if review.get("dataset_revision") != revision:
            raise ValueError(f"{name} source revision differs from reviewed register")
        configs = review.get("configs")
        if not isinstance(configs, list) or config not in configs:
            raise ValueError(f"{name} source config differs from reviewed register")

        raw_shards = shard_map[name]
        if not isinstance(raw_shards, list) or not raw_shards:
            raise ValueError(f"{name} requires at least one encoded shard")

        shards: list[dict[str, Any]] = []
        for shard_number, raw_shard in enumerate(raw_shards):
            field = f"{name}.shards[{shard_number}]"
            raw_shard = require_object(raw_shard, field)
            token_path = resolve(
                shard_map_path.parent, raw_shard.get("tokens_path"), f"{field}.tokens_path"
            )
            token_manifest_path = resolve(
                shard_map_path.parent,
                raw_shard.get("token_manifest_path"),
                f"{field}.token_manifest_path",
            )
            metadata = require_object(
                json.loads(token_manifest_path.read_text(encoding="utf-8")),
                f"{field}.token_manifest",
            )
            if metadata.get("split") != split:
                raise ValueError(f"{field} token manifest split must be {split!r}")
            if metadata.get("tokenizer_sha256") != tokenizer_sha256:
                raise ValueError(f"{field} tokenizer SHA-256 mismatch")

            token_count = require_positive_integer(metadata.get("tokens"), f"{field}.tokens")
            document_count = require_positive_integer(
                metadata.get("documents"), f"{field}.documents"
            )
            token_id_min = metadata.get("token_id_min")
            token_id_max = metadata.get("token_id_max")
            if (
                isinstance(token_id_min, bool)
                or not isinstance(token_id_min, int)
                or isinstance(token_id_max, bool)
                or not isinstance(token_id_max, int)
                or token_id_min < 0
                or token_id_max < token_id_min
            ):
                raise ValueError(f"{field} has invalid token ID bounds")
            if require_sha256(metadata.get("output_sha256"), f"{field}.output_sha256") != sha256_file(
                token_path
            ):
                raise ValueError(f"{field} token file SHA-256 mismatch")

            storage_format = metadata.get("storage_format")
            if storage_format == "torch":
                loader_storage_format = "torch"
            elif storage_format == RAW_INT32_FORMAT:
                expected_bytes = token_count * 4
                if (
                    metadata.get("dtype") != "int32"
                    or metadata.get("byte_order") != "little"
                    or metadata.get("token_file_bytes") != expected_bytes
                    or token_path.stat().st_size != expected_bytes
                ):
                    raise ValueError(f"{field} has invalid raw-int32 dtype, byte order, or size")
                loader_storage_format = "raw-int32"
            else:
                raise ValueError(f"{field} has unsupported storage_format {storage_format!r}")

            index_path = resolve(
                token_manifest_path.parent,
                metadata.get("document_index"),
                f"{field}.document_index",
            )
            expected_index_sha = require_sha256(
                metadata.get("document_index_sha256"),
                f"{field}.document_index_sha256",
            )
            if expected_index_sha != sha256_file(index_path):
                raise ValueError(f"{field} document-index SHA-256 mismatch")

            expected_fields = {
                "source_id": source_id,
                "config": config,
                "dataset_revision": revision,
                "declared_license": license_name,
                "license_review_status": "verified",
                "primary_category": name,
                "split": split,
            }
            documents_seen = 0
            previous_end = 0
            with index_path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        raise ValueError(
                            f"{field} document index has a blank line at {line_number}"
                        )
                    try:
                        document = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"{field} document index has invalid JSON at {line_number}"
                        ) from error
                    document = require_object(document, f"{field} document index line {line_number}")
                    for key, expected_value in expected_fields.items():
                        if document.get(key) != expected_value:
                            raise ValueError(
                                f"{field} document index line {line_number} mismatched {key}"
                            )

                    declared_index = document.get("document_index")
                    if declared_index is not None and (
                        isinstance(declared_index, bool)
                        or not isinstance(declared_index, int)
                        or declared_index != documents_seen
                    ):
                        raise ValueError(
                            f"{field} document index line {line_number} is not sequential"
                        )
                    start = document.get("token_start")
                    end = document.get("token_end_exclusive")
                    for value, label in (
                        (start, f"{field}.token_start"),
                        (end, f"{field}.token_end_exclusive"),
                    ):
                        if isinstance(value, bool) or not isinstance(value, int):
                            raise TypeError(f"{label} must be an integer")
                    if start != previous_end or end <= start or end > token_count:
                        raise ValueError(
                            f"{field} document index line {line_number} has a gap, overlap, "
                            "empty span, or out-of-range boundary"
                        )
                    previous_end = end
                    documents_seen += 1

            if documents_seen != document_count:
                raise ValueError(f"{field} document-index count differs from token manifest")
            if previous_end != token_count:
                raise ValueError(f"{field} document index does not cover the full token shard")

            shards.append(
                {
                    "source_id": source_id,
                    "dataset_revision": revision,
                    "config": config,
                    "declared_license": license_name,
                    "split": split,
                    "tokens_path": str(token_path),
                    "token_manifest_path": str(token_manifest_path),
                    "token_manifest_sha256": sha256_file(token_manifest_path),
                    "storage_format": loader_storage_format,
                }
            )

        output[name] = {
            "weight": float(weight),
            "max_exposure": max_exposure,
            "shards": shards,
        }

    total_weight = sum(category["weight"] for category in output.values())
    if not math.isclose(total_weight, 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(f"mixture weights must sum to 1.0; got {total_weight}")

    return {
        "schema_version": SCHEMA,
        "split": split,
        "tokenizer_sha256": tokenizer_sha256,
        "source_review_register": {
            "path": str(source_register_path),
            "sha256": sha256_file(source_register_path),
        },
        "shard_map": {
            "path": str(shard_map_path),
            "sha256": sha256_file(shard_map_path),
        },
        "categories": output,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixture-config", type=Path, required=True)
    parser.add_argument("--source-register", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--shard-map", type=Path, required=True)
    parser.add_argument("--split", choices=sorted(SPLITS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = build_category_mixture_manifest(
        mixture_config=json.loads(args.mixture_config.read_text(encoding="utf-8")),
        source_register=json.loads(args.source_register.read_text(encoding="utf-8")),
        source_register_path=args.source_register,
        tokenizer_path=args.tokenizer,
        shard_map=json.loads(args.shard_map.read_text(encoding="utf-8")),
        shard_map_path=args.shard_map,
        split=args.split,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "schema_version": SCHEMA,
                "split": args.split,
                "categories": len(result["categories"]),
                "shards": sum(
                    len(category["shards"]) for category in result["categories"].values()
                ),
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
