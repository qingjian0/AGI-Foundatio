"""Deterministic text filtering, exact/normalized deduplication and document splits.

Input is UTF-8 JSONL with at least a `text` field. Source/license metadata is
preserved in the manifest; this utility does not acquire or grant data rights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def assign_split(key: str, train: float, validation: float) -> str:
    value = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16) / 2**64
    if value < train:
        return "train"
    if value < train + validation:
        return "validation"
    return "test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--max-chars", type=int, default=100_000)
    parser.add_argument("--train-ratio", type=float, default=0.98)
    parser.add_argument("--validation-ratio", type=float, default=0.01)
    args = parser.parse_args()
    if args.min_chars < 1 or args.max_chars < args.min_chars:
        raise ValueError("invalid character length limits")
    if not 0 < args.train_ratio < 1 or not 0 < args.validation_ratio < 1:
        raise ValueError("split ratios must be between zero and one")
    if args.train_ratio + args.validation_ratio >= 1:
        raise ValueError("train + validation ratios must be below one")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    outputs = {name: (args.output_dir / f"{name}.jsonl").open("w", encoding="utf-8")
               for name in ("train", "validation", "test")}
    counts: Counter[str] = Counter()
    source_records = []
    try:
        for path in args.input:
            source_records.append({"path": str(path), "sha256": digest_file(path)})
            with path.open("r", encoding="utf-8", errors="strict") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    counts["input"] += 1
                    record = json.loads(line)
                    text = record.get("text")
                    if not isinstance(text, str):
                        counts["missing_text"] += 1
                        continue
                    cleaned = unicodedata.normalize("NFC", text).strip()
                    if len(cleaned) < args.min_chars or len(cleaned) > args.max_chars:
                        counts["length_filtered"] += 1
                        continue
                    if "\ufffd" in cleaned or "\x00" in cleaned:
                        counts["encoding_filtered"] += 1
                        continue
                    key = digest(normalize(cleaned))
                    if key in seen:
                        counts["duplicates"] += 1
                        continue
                    seen.add(key)
                    split = assign_split(key, args.train_ratio, args.validation_ratio)
                    record["text"] = cleaned
                    record["split"] = split
                    outputs[split].write(json.dumps(record, ensure_ascii=False) + "\n")
                    counts[split] += 1
    finally:
        for handle in outputs.values():
            handle.close()

    manifest = {
        "format_version": 1,
        "inputs": source_records,
        "filters": {"min_chars": args.min_chars, "max_chars": args.max_chars,
                    "replacement_char": "reject", "null_byte": "reject"},
        "deduplication": "exact SHA-256 of NFKC + whitespace-collapsed + casefolded text",
        "split": {"method": "stable hash of normalized document", "train": args.train_ratio,
                  "validation": args.validation_ratio,
                  "test": 1 - args.train_ratio - args.validation_ratio},
        "counts": dict(counts),
        "limitations": [
            "No semantic/near-duplicate detection.",
            "No language identification or domain quality classifier.",
            "Source license and collection provenance must be audited separately.",
            "Run benchmark contamination checks before training.",
        ],
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(dict(counts), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
