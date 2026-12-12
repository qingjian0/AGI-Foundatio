"""Train a SentencePiece BPE tokenizer from filtered JSONL or plain-text files."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import sentencepiece as spm

from agi_ai.corpus_io import (
    iter_text_documents,
    iter_tokenizer_chunks,
    validate_tokenizer_training_splits,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--input-format", choices=("jsonl", "text"), default="jsonl")
    parser.add_argument("--model-prefix", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, choices=(16_384, 24_576, 32_768),
                        default=16_384)
    parser.add_argument("--character-coverage", type=float, default=0.9995)
    parser.add_argument("--chunk-bytes", type=int, default=32768)
    parser.add_argument("--max-sentence-length", type=int, default=65536)
    args = parser.parse_args()
    if args.chunk_bytes < 4 or args.max_sentence_length < args.chunk_bytes:
        parser.error("--chunk-bytes must be at least 4 and no greater than --max-sentence-length")
    missing = [str(path) for path in args.input if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"input files not found: {missing}")
    args.model_prefix.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="agi100m-tokenizer-") as temp_dir:
        training_text = Path(temp_dir) / "documents.txt"
        documents = 0
        chunks = 0
        split_values: set[str | None] = set()
        with training_text.open("w", encoding="utf-8") as handle:
            for text, metadata in iter_text_documents(args.input, args.input_format):
                split_value = metadata.get("split")
                split_values.add(str(split_value) if split_value is not None else None)
                for chunk in iter_tokenizer_chunks(text, args.chunk_bytes):
                    handle.write(chunk + "\n")
                    chunks += 1
                documents += 1
        if documents == 0:
            raise ValueError("no non-empty documents found in tokenizer input")
        validate_tokenizer_training_splits(
            split_values, require_train_label=args.input_format == "jsonl"
        )
        spm.SentencePieceTrainer.train(
            input=str(training_text),
            model_prefix=str(args.model_prefix),
            model_type="bpe",
            vocab_size=args.vocab_size,
            character_coverage=args.character_coverage,
            byte_fallback=True,
            hard_vocab_limit=False,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            shuffle_input_sentence=True,
            max_sentence_length=args.max_sentence_length,
        )
    print(
        f"documents={documents} chunks={chunks} model={args.model_prefix}.model "
        f"vocab_size={args.vocab_size} max_sentence_length={args.max_sentence_length}"
    )


if __name__ == "__main__":
    main()
