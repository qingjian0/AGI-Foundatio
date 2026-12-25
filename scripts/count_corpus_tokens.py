"""Count SentencePiece tokens by split, language and source."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise SystemExit("Install optional data dependencies: pip install -e '.[data]'") from exc
    processor = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    splits, languages, sources, categories = Counter(), Counter(), Counter(), Counter()
    documents = characters = 0
    for path in args.input:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                text = record.get("text")
                split = record.get("split")
                if not isinstance(text, str) or split not in {"train", "validation", "test"}:
                    raise ValueError(f"invalid text/split at {path}:{number}")
                count = len(processor.encode(text, out_type=int))
                if processor.eos_id() >= 0:
                    count += 1
                splits[split] += count
                classification = record.get("classification") or {}
                languages[str(record.get("language_stratum") or classification.get("language", "unknown"))] += count
                sources[str((record.get("source") or {}).get("source_id", "unknown"))] += count
                categories[str(record.get("primary_category") or "unspecified")] += count
                documents += 1
                characters += len(text)
    report = {"format_version": 1, "tokenizer": str(args.tokenizer),
              "tokenizer_sha256": sha256_file(args.tokenizer),
              "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in args.input],
              "documents": documents, "characters": characters,
              "tokens_by_split": dict(splits), "tokens_by_language": dict(languages),
              "tokens_by_source": dict(sources), "tokens_by_primary_category": dict(categories),
              "total_tokens": sum(splits.values()),
              "counting": "SentencePiece pieces plus one EOS per document when EOS exists."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
