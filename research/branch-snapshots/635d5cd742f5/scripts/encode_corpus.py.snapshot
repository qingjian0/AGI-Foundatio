"""Encode JSONL/plain-text corpora with document provenance and bounded-memory output."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import sentencepiece as spm
import torch

from agi_ai.corpus_io import iter_text_documents
from agi_ai.reversible_codec import PROFILE_SCHEMA, escape, unescape
from agi_ai.token_storage import RAW_INT32_FORMAT, write_int32_values


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def temporary_path(target: Path) -> Path:
    descriptor, name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    os.close(descriptor)
    return Path(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--input-format", choices=("jsonl", "text"), default="jsonl")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--reversible-profile", type=Path, help="Verified raw-text tokenizer profile")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--document-index", type=Path)
    parser.add_argument(
        "--storage-format",
        choices=("torch", "raw-int32"),
        default="torch",
        help="Use raw-int32 for corpus-scale encoding without a corpus-sized Python list.",
    )
    args = parser.parse_args()

    processor = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    profile_digest = None
    if args.reversible_profile is not None:
        if args.input_format != "jsonl" or args.storage_format != "raw-int32":
            raise ValueError("Reversible profile requires JSONL and raw-int32 storage")
        raw_profile = args.reversible_profile.read_bytes()
        profile = json.loads(raw_profile)
        if not isinstance(profile, dict) or profile.get("schema_version") != PROFILE_SCHEMA:
            raise ValueError("Unknown reversible tokenizer profile")
        if profile.get("tokenizer_sha256") != sha256_file(args.tokenizer):
            raise ValueError("Reversible profile tokenizer SHA-256 mismatch")
        if profile.get("vocab_size") != processor.get_piece_size():
            raise ValueError("Reversible profile vocabulary mismatch")
        profile_digest = hashlib.sha256(raw_profile).hexdigest()
    eos_id = processor.eos_id()
    if eos_id < 0:
        raise ValueError("tokenizer must define an EOS token to preserve document boundaries")

    document_index = args.document_index or args.output.with_suffix(
        args.output.suffix + ".docs.jsonl"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    document_index.parent.mkdir(parents=True, exist_ok=True)
    resolved_paths = {
        args.output.resolve(),
        args.manifest.resolve(),
        document_index.resolve(),
    }
    if len(resolved_paths) != 3:
        raise ValueError("token output, manifest, and document index paths must be distinct")

    output_tmp = temporary_path(args.output)
    index_tmp = temporary_path(document_index)
    manifest_tmp = temporary_path(args.manifest)
    token_ids: list[int] | None = [] if args.storage_format == "torch" else None
    docs = 0
    token_count = 0
    token_id_min: int | None = None
    token_id_max: int | None = None
    split_values: set[str | None] = set()
    source_counts: dict[str, int] = {}

    try:
        with index_tmp.open("w", encoding="utf-8") as index_handle:
            token_handle = output_tmp.open("wb") if args.storage_format == "raw-int32" else None
            try:
                for text, metadata in iter_text_documents(
                    args.input, args.input_format, preserve_raw=profile_digest is not None,
                ):
                    split_value = metadata.get("split")
                    split = str(split_value) if split_value is not None else None
                    if args.input_format == "jsonl" and split is None:
                        raise ValueError("JSONL encoder input must carry an explicit split label")
                    split_values.add(split)
                    if len(split_values) > 1:
                        raise ValueError(
                            "input files contain mixed or missing split labels; encode each split separately"
                        )
                    source_value = metadata.get("source_id")
                    source_id = str(source_value) if source_value is not None else None
                    if source_id is not None:
                        source_counts[source_id] = source_counts.get(source_id, 0) + 1

                    token_start = token_count
                    encoded = processor.encode(
                        escape(text) if profile_digest is not None else text, out_type=int,
                    )
                    if profile_digest is not None and unescape(processor.decode(encoded)) != text:
                        raise ValueError(f"Reversible tokenizer lost bytes in document {docs}")
                    encoded.append(eos_id)
                    current_min = min(encoded)
                    current_max = max(encoded)
                    token_id_min = current_min if token_id_min is None else min(token_id_min, current_min)
                    token_id_max = current_max if token_id_max is None else max(token_id_max, current_max)
                    if token_handle is not None:
                        write_int32_values(token_handle, encoded)
                    else:
                        assert token_ids is not None
                        token_ids.extend(encoded)
                    token_count += len(encoded)
                    token_end = token_count

                    index_handle.write(json.dumps({
                        "document_index": docs,
                        "record_id": metadata.get("record_id"),
                        "source_id": source_id,
                        "config": metadata.get("config"),
                        "dataset_revision": metadata.get("dataset_revision"),
                        "source_url": metadata.get("source_url"),
                        "declared_license": metadata.get("declared_license"),
                        "license_review_status": metadata.get("license_review_status"),
                        "document_url": metadata.get("document_url"),
                        "primary_category": metadata.get("primary_category"),
                        "content_sha256": metadata.get("content_sha256"),
                        "split": split,
                        "token_start": token_start,
                        "token_end_exclusive": token_end,
                    }, ensure_ascii=False) + "\n")
                    docs += 1
            finally:
                if token_handle is not None:
                    token_handle.flush()
                    os.fsync(token_handle.fileno())
                    token_handle.close()
            index_handle.flush()
            os.fsync(index_handle.fileno())

        if docs == 0 or token_count == 0:
            raise ValueError("no non-empty documents found")
        if token_ids is not None:
            torch.save(torch.tensor(token_ids, dtype=torch.int32), output_tmp)
        os.replace(output_tmp, args.output)
        os.replace(index_tmp, document_index)

        manifest = {
            "format_version": 3,
            "input_format": args.input_format,
            "split": next(iter(split_values)) if split_values else None,
            "tokenizer": str(args.tokenizer),
            "tokenizer_sha256": sha256_file(args.tokenizer),
            "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in args.input],
            "documents": docs,
            "tokens": token_count,
            "dtype": "int32",
            "storage_format": "torch" if args.storage_format == "torch" else RAW_INT32_FORMAT,
            "byte_order": "little" if args.storage_format == "raw-int32" else None,
            "token_file_bytes": args.output.stat().st_size,
            "token_id_min": token_id_min,
            "token_id_max": token_id_max,
            "document_index": str(document_index.resolve()),
            "document_index_sha256": sha256_file(document_index),
            "source_document_counts": source_counts,
            "output_sha256": sha256_file(args.output),
            "note": (
                "EOS and document token spans are preserved; encode train/validation/test separately. "
                "raw-int32 uses a little-endian int32 file and can be memory-mapped for pretraining."
            ),
        }
        if profile_digest is not None:
            manifest["tokenizer_profile_sha256"] = profile_digest
        manifest_tmp.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(manifest_tmp, args.manifest)
        print(
            f"documents={docs} tokens={token_count} split={manifest['split']} "
            f"storage={manifest['storage_format']} output={args.output}"
        )
    finally:
        for temporary in (output_tmp, index_tmp, manifest_tmp):
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
