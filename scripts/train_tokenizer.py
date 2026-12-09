"""Train a SentencePiece BPE tokenizer from newline-delimited text files."""

from __future__ import annotations

import argparse
from pathlib import Path

import sentencepiece as spm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--model-prefix", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, choices=(16_384, 24_576, 32_768),
                        default=16_384)
    parser.add_argument("--character-coverage", type=float, default=0.9995)
    args = parser.parse_args()
    missing = [str(path) for path in args.input if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"input files not found: {missing}")
    args.model_prefix.parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=[str(path) for path in args.input],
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
    )
    print(f"model={args.model_prefix}.model vocab_size={args.vocab_size}")


if __name__ == "__main__":
    main()
