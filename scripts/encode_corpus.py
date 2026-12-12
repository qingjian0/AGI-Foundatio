"""Encode filtered JSONL/plain-text documents and preserve token-to-document provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import sentencepiece as spm
import torch

from agi_ai.corpus_io import iter_text_documents


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--input-format", choices=("jsonl", "text"), default="jsonl")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--document-index", type=Path)
    args = parser.parse_args()

    processor = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    eos_id = processor.eos_id()
    if eos_id < 0:
        raise ValueError("tokenizer must define an EOS token to preserve document boundaries")

    ids: list[int] = []
    docs = 0
    split_values: set[str | None] = set()
    source_counts: dict[str, int] = {}
    document_index = args.document_index or args.output.with_suffix(
        args.output.suffix + ".docs.jsonl"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    document_index.parent.mkdir(parents=True, exist_ok=True)

    with document_index.open("w", encoding="utf-8") as index_handle:
        for text, metadata in iter_text_documents(args.input, args.input_format):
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

            token_start = len(ids)
            ids.extend(processor.encode(text, out_type=int))
            ids.append(eos_id)
            token_end = len(ids)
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

    if not ids:
        document_index.unlink(missing_ok=True)
        raise ValueError("no non-empty documents found")

    token_tensor = torch.tensor(ids, dtype=torch.int32)
    torch.save(token_tensor, args.output)
    manifest = {
        "format_version": 2,
        "input_format": args.input_format,
        "split": next(iter(split_values)) if split_values else None,
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in args.input],
        "documents": docs,
        "tokens": len(ids),
        "dtype": "int32",
        "document_index": str(document_index),
        "document_index_sha256": sha256_file(document_index),
        "source_document_counts": source_counts,
        "output_sha256": sha256_file(args.output),
        "note": "EOS and document token spans are preserved; encode train/validation/test separately.",
    }
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(f"documents={docs} tokens={len(ids)} split={manifest['split']} output={args.output}")


if __name__ == "__main__":
    main()
