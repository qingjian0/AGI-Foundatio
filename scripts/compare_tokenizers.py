"""Compare SentencePiece tokenizers on the exact same newline-delimited corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Protocol


class Processor(Protocol):
    def encode(self, text: str, out_type: type = int) -> list: ...
    def id_to_piece(self, index: int) -> str: ...
    def unk_id(self) -> int: ...


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def evaluate_tokenizer(processor: Processor, documents: list[str]) -> dict:
    lengths = []
    total_chars = 0
    total_utf8_bytes = 0
    total_tokens = 0
    unknown_tokens = 0
    byte_fallback_tokens = 0
    for document in documents:
        ids = processor.encode(document, out_type=int)
        lengths.append(len(ids))
        total_chars += len(document)
        total_utf8_bytes += len(document.encode("utf-8"))
        total_tokens += len(ids)
        unknown_tokens += sum(token_id == processor.unk_id() for token_id in ids)
        byte_fallback_tokens += sum(
            processor.id_to_piece(token_id).startswith("<0x") for token_id in ids
        )
    return {
        "documents": len(documents),
        "characters": total_chars,
        "utf8_bytes": total_utf8_bytes,
        "tokens": total_tokens,
        "characters_per_token": total_chars / total_tokens if total_tokens else 0.0,
        "utf8_bytes_per_token": total_utf8_bytes / total_tokens if total_tokens else 0.0,
        "unknown_tokens": unknown_tokens,
        "unknown_token_rate": unknown_tokens / total_tokens if total_tokens else 0.0,
        "byte_fallback_tokens": byte_fallback_tokens,
        "byte_fallback_rate": byte_fallback_tokens / total_tokens if total_tokens else 0.0,
        "sequence_length": {
            "p50": percentile(lengths, 0.50),
            "p90": percentile(lengths, 0.90),
            "p95": percentile(lengths, 0.95),
            "max": max(lengths, default=0),
        },
    }


def read_documents(paths: list[Path], max_documents: int | None = None) -> list[str]:
    documents = []
    for path in paths:
        with path.open("r", encoding="utf-8", errors="strict") as handle:
            for line in handle:
                value = line.strip()
                if value:
                    documents.append(value)
                    if max_documents is not None and len(documents) >= max_documents:
                        return documents
    return documents


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--tokenizer", action="append", required=True,
                        help="Tokenizer as NAME=MODEL_PATH; repeat for each candidate")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-documents", type=int, default=None)
    args = parser.parse_args()
    if args.max_documents is not None and args.max_documents < 1:
        raise ValueError("--max-documents must be positive")
    missing = [str(path) for path in args.input if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"input files not found: {missing}")
    documents = read_documents(args.input, args.max_documents)
    if not documents:
        raise ValueError("no non-empty documents found")

    import sentencepiece as spm

    results = {}
    tokenizer_files = {}
    for item in args.tokenizer:
        if "=" not in item:
            raise ValueError(f"invalid --tokenizer value {item!r}; expected NAME=MODEL_PATH")
        name, raw_path = item.split("=", 1)
        model_path = Path(raw_path)
        if not name or not model_path.is_file():
            raise ValueError(f"invalid tokenizer name or missing model: {item!r}")
        processor = spm.SentencePieceProcessor(model_file=str(model_path))
        results[name] = evaluate_tokenizer(processor, documents)
        tokenizer_files[name] = {"path": str(model_path), "sha256": sha256_file(model_path)}

    input_hashes = {str(path): sha256_file(path) for path in args.input}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "method": "same-document-set-sentencepiece-comparison",
        "input_sha256": input_hashes,
        "tokenizers": tokenizer_files,
        "max_documents": args.max_documents,
        "evaluated_documents": len(documents),
        "results": results,
        "interpretation": (
            "Compare token counts and sequence lengths on this identical corpus. "
            "Lower tokens per byte improves compression but does not by itself imply "
            "better downstream model quality."
        ),
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"documents": len(documents), "tokenizers": list(results),
                      "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
