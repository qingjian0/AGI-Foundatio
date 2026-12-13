"""Train a deterministic SentencePiece tokenizer from acquired JSONL shards."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import sentencepiece as spm


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_text_corpus(inputs: list[Path], output: Path, max_documents: int = 0) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    documents = characters = 0
    with output.open("w", encoding="utf-8") as target:
        for source in sorted(inputs, key=lambda item: item.as_posix()):
            with source.open(encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{source}:{line_no}: invalid JSON") from exc
                    text = row.get("text") if isinstance(row, dict) else None
                    if not isinstance(text, str) or not text.strip():
                        continue
                    normalized = " ".join(text.split())
                    target.write(normalized + "\n")
                    documents += 1
                    characters += len(normalized)
                    if max_documents and documents >= max_documents:
                        break
            if max_documents and documents >= max_documents:
                break
    return {"documents": documents, "characters": characters,
            "text_corpus_sha256": sha256_file(output)}


def train(inputs: list[Path], output_dir: Path, vocab_size: int = 16000,
          model_type: str = "bpe", character_coverage: float = 0.9995,
          max_documents: int = 0) -> dict:
    if vocab_size < 256:
        raise ValueError("vocab_size must be at least 256")
    output_dir.mkdir(parents=True, exist_ok=True)
    text_path = output_dir / "tokenizer-training.txt"
    corpus = build_text_corpus(inputs, text_path, max_documents)
    if corpus["documents"] == 0:
        raise ValueError("no non-empty documents available for tokenizer training")
    prefix = output_dir / "agi-100m-sp16k"
    spm.SentencePieceTrainer.train(
        input=str(text_path),
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        num_threads=1,
        shuffle_input_sentence=False,
        input_sentence_size=0,
        hard_vocab_limit=False,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=-1,
    )
    model_path = prefix.with_suffix(".model")
    vocab_path = prefix.with_suffix(".vocab")
    manifest = {
        "tokenizer": "sentencepiece",
        "model_type": model_type,
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": spm.SentencePieceProcessor(model_file=str(model_path)).get_piece_size(),
        "character_coverage": character_coverage,
        "training_corpus": corpus,
        "input_shards": [{"path": str(path), "sha256": sha256_file(path)} for path in sorted(inputs)],
        "model_sha256": sha256_file(model_path),
        "vocab_sha256": sha256_file(vocab_path),
        "deterministic_settings": {"num_threads": 1, "shuffle_input_sentence": False,
                                   "input_sentence_size": 0},
    }
    (output_dir / "tokenizer-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    text_path.unlink()
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--model-type", choices=("bpe", "unigram", "char", "word"), default="bpe")
    parser.add_argument("--character-coverage", type=float, default=0.9995)
    parser.add_argument("--max-documents", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(train(args.input, args.output_dir, args.vocab_size,
                           args.model_type, args.character_coverage, args.max_documents),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
