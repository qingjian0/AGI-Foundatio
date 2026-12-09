"""Encode a text corpus and emit token IDs plus a provenance manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import sentencepiece as spm
import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    processor = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    ids: list[int] = []
    docs = 0
    for path in args.input:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8", errors="strict") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                ids.extend(processor.encode(text, out_type=int))
                ids.append(processor.eos_id())
                docs += 1
    if not ids:
        raise ValueError("no non-empty documents found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    token_tensor = torch.tensor(ids, dtype=torch.int32)
    torch.save(token_tensor, args.output)
    manifest = {
        "format_version": 1,
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in args.input],
        "documents": docs,
        "tokens": len(ids),
        "dtype": "int32",
        "output_sha256": sha256_file(args.output),
        "note": "Record source licenses, collection dates, filters and split IDs alongside this manifest.",
    }
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(f"documents={docs} tokens={len(ids)} output={args.output}")


if __name__ == "__main__":
    main()
