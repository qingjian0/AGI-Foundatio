"""Build a sampler-ready category mixture manifest from encoded shards."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
from typing import Any

from agi_ai.token_storage import RAW_INT32_FORMAT

SCHEMA = "agi100m-category-mixture-manifest-v1"

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def resolve(base: Path, value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty path")
    p = Path(value)
    return p if p.is_absolute() else (base / p).resolve()

def build_category_mixture_manifest(*, mixture_config: dict, source_register: dict,
    source_register_path: Path, tokenizer_path: Path, shard_map: dict,
    shard_map_path: Path, split: str) -> dict:
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    categories = mixture_config.get("categories")
    if not isinstance(categories, list) or not categories:
        raise ValueError("mixture config requires categories")
    ids = [x.get("id") for x in categories]
    if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("mixture category IDs must be non-empty and unique")
    if set(shard_map) != set(ids):
        raise ValueError("shard map categories must exactly match mixture config categories")
    tokenizer_sha = sha256_file(tokenizer_path)
    output = {}
    for cat in categories:
        name, source_id = cat["id"], cat.get("source")
        revision, config = cat.get("revision"), cat.get("config") or "default-config"
        weight = cat.get("weight")
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError(f"{name} weight must be finite and positive")
        review = source_register.get(source_id)
        if not isinstance(review, dict):
            raise ValueError(f"{name} source {source_id!r} is absent from source register")
        if review.get("license_review_status") != "verified":
            raise ValueError(f"{name} source {source_id!r} is not rights-verified")
        reviewer, license_name = review.get("reviewed_by"), review.get("license")
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError(f"{name} source lacks a named reviewer")
        if review.get("dataset_revision") != revision or config not in review.get("configs", []):
            raise ValueError(f"{name} source revision/config differs from reviewed register")
        if not isinstance(license_name, str) or not license_name.strip():
            raise ValueError(f"{name} source has no declared license")
        raw_shards = shard_map[name]
        if not isinstance(raw_shards, list) or not raw_shards:
            raise ValueError(f"{name} requires at least one encoded shard")
        shards = []
        for i, raw in enumerate(raw_shards):
            field = f"{name}.shards[{i}]"
            if not isinstance(raw, dict):
                raise TypeError(f"{field} must be an object")
            token_path = resolve(shard_map_path.parent, raw.get("tokens_path"), field + ".tokens_path")
            tm_path = resolve(shard_map_path.parent, raw.get("token_manifest_path"), field + ".token_manifest_path")
            if not token_path.is_file() or not tm_path.is_file():
                raise FileNotFoundError(f"{field} token file or manifest is missing")
            tm = json.loads(tm_path.read_text(encoding="utf-8"))
            if not isinstance(tm, dict):
                raise TypeError(f"{field} token manifest must be an object")
            if tm.get("split") != split:
                raise ValueError(f"{field} token manifest split must be {split!r}")
            if tm.get("tokenizer_sha256") != tokenizer_sha:
                raise ValueError(f"{field} tokenizer SHA-256 mismatch")
            if (
                isinstance(tm.get("tokens"), bool)
                or not isinstance(tm.get("tokens"), int)
                or tm["tokens"] <= 0
            ):
                raise ValueError(f"{field} has invalid token count")
            if (
                isinstance(tm.get("documents"), bool)
                or not isinstance(tm.get("documents"), int)
                or tm["documents"] <= 0
            ):
                raise ValueError(f"{field} has invalid document count")
            token_id_min, token_id_max = tm.get("token_id_min"), tm.get("token_id_max")
            if (
                isinstance(token_id_min, bool)
                or not isinstance(token_id_min, int)
                or isinstance(token_id_max, bool)
                or not isinstance(token_id_max, int)
                or token_id_min < 0
                or token_id_max < token_id_min
            ):
                raise ValueError(f"{field} has invalid token ID bounds")
            if tm.get("output_sha256") != sha256_file(token_path):
                raise ValueError(f"{field} token file SHA-256 mismatch")
            index_raw, index_sha = tm.get("document_index"), tm.get("document_index_sha256")
            index_path = resolve(tm_path.parent, index_raw, field + ".document_index")
            if not isinstance(index_sha, str) or not index_path.is_file() or sha256_file(index_path) != index_sha:
                raise ValueError(f"{field} document-index SHA-256 mismatch")
            count = 0
            with index_path.open(encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, 1):
                    if not line.strip():
                        raise ValueError(f"{field} document index contains a blank line at {line_no}")
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise TypeError(f"{field} document index line {line_no} must be an object")
                    expected = {"source_id": source_id, "config": config,
                        "dataset_revision": revision, "declared_license": license_name,
                        "license_review_status": "verified", "primary_category": name, "split": split}
                    for key, value in expected.items():
                        if row.get(key) != value:
                            raise ValueError(f"{field} document index line {line_no} mismatched {key}")
                    count += 1
            if count != tm["documents"]:
                raise ValueError(f"{field} document-index count differs from token manifest")
            source_storage_format = tm.get("storage_format")
            if source_storage_format == "torch":
                loader_storage_format = "torch"
            elif source_storage_format == RAW_INT32_FORMAT:
                if (
                    tm.get("dtype") != "int32"
                    or tm.get("byte_order") != "little"
                    or tm.get("token_file_bytes") != tm["tokens"] * 4
                ):
                    raise ValueError(f"{field} has invalid raw-int32 dtype, byte order, or size")
                loader_storage_format = "raw-int32"
            else:
                raise ValueError(f"{field} has unsupported storage_format {source_storage_format!r}")
            shards.append({"source_id": source_id, "dataset_revision": revision,
                "config": config, "declared_license": license_name, "split": split,
                "tokens_path": str(token_path), "token_manifest_path": str(tm_path),
                "token_manifest_sha256": sha256_file(tm_path),
                "storage_format": loader_storage_format})
        max_exposure = cat.get("max_exposure")
        if max_exposure is not None and (
            isinstance(max_exposure, bool)
            or not isinstance(max_exposure, (int, float))
            or not math.isfinite(max_exposure)
            or max_exposure <= 0
        ):
            raise ValueError(f"{name} max_exposure must be finite and positive")
        output[name] = {"weight": float(weight), "max_exposure": max_exposure, "shards": shards}
    total = sum(x["weight"] for x in output.values())
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"mixture weights must sum to 1.0; got {total}")
    return {"schema_version": SCHEMA, "split": split,
        "tokenizer_sha256": tokenizer_sha,
        "source_review_register": {"path": str(source_register_path.resolve()),
            "sha256": sha256_file(source_register_path)}, "categories": output}

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mixture-config", type=Path, required=True)
    p.add_argument("--source-register", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--shard-map", type=Path, required=True)
    p.add_argument("--split", choices=("train", "validation", "test"), required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = build_category_mixture_manifest(
        mixture_config=json.loads(a.mixture_config.read_text(encoding="utf-8")),
        source_register=json.loads(a.source_register.read_text(encoding="utf-8")),
        source_register_path=a.source_register, tokenizer_path=a.tokenizer,
        shard_map=json.loads(a.shard_map.read_text(encoding="utf-8")),
        shard_map_path=a.shard_map, split=a.split)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"schema_version": SCHEMA, "split": a.split,
        "categories": len(result["categories"]),
        "shards": sum(len(x["shards"]) for x in result["categories"].values()),
        "output": str(a.output)}, ensure_ascii=False))

if __name__ == "__main__":
    main()
