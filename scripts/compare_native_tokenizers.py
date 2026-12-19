"""Measure sequence cost on identical UTF-8 documents; no model is evaluated."""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import sentencepiece as spm


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def compare(paths: list[Path], tokenizer):
    groups = defaultdict(list)
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                document, split = row["text"], row["split"]
                if not isinstance(document, str) or not document.strip():
                    raise ValueError("Each document must have non-empty text")
                if not isinstance(split, str) or not split:
                    raise ValueError("Each document must have an explicit split")
                normalized = " ".join(unicodedata.normalize("NFKC", document).split())
                if normalized in seen:
                    raise ValueError("Duplicate normalized input document")
                seen.add(normalized)
                ids = tokenizer.encode(document, out_type=int)
                if not ids:
                    raise ValueError("Tokenizer emitted no IDs for a non-empty document")
                groups[split].append((
                    len(document.encode("utf-8")), len(ids),
                    int(tokenizer.decode(ids) == document),
                ))
    if not seen:
        raise ValueError("No documents")
    result = {}
    for split, docs in sorted(groups.items()):
        original, sp_units, roundtrips = (sum(values) for values in zip(*docs, strict=True))
        result[split] = {
            "documents": len(docs), "utf8_byte_tokens": original,
            "sentencepiece_without_eos": sp_units,
            "sentencepiece_with_one_eos_per_document": sp_units + len(docs),
            "raw_bytes_per_piece": original / sp_units,
            "observed_min_bytes_per_piece": min(b / s for b, s, _ in docs),
            "observed_max_bytes_per_piece": max(b / s for b, s, _ in docs),
            "estimate_original_bytes_per_2048_sentencepiece_tokens": round(2048 * original / sp_units),
            "exact_text_roundtrip_documents": roundtrips,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    result = {
        "kind": "same_original_text_sequence_cost_no_training",
        "sentencepiece_version": spm.__version__,
        "tokenizer_sha256": file_hash(args.tokenizer),
        "vocabulary": tokenizer.get_piece_size(),
        "inputs": [{"file": p.name, "sha256": file_hash(p)} for p in args.input],
        "splits": compare(args.input, tokenizer),
        "caveats": [
            "Neither primary count includes document separators; with-EOS count is separate.",
            "Byte means 1 ID per original UTF-8 byte, not 1 ID per Unicode character.",
            "Capacity is estimated from aggregate ratios, not a measured long-context window.",
            "SentencePiece normalization can discard textual distinctions; exact roundtrips are counted.",
            "English tutorial is one domain; no training, quality or throughput inference.",
        ],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
