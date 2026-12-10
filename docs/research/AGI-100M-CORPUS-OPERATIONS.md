# AGI-100M corpus operations

## 1. Bounded acquisition

Install optional data dependencies with `pip install -e '.[data]'`. Pin the
Hugging Face dataset to an immutable commit SHA and start with 1,000 records
or 50 MiB, not a full-dataset download:

    python scripts/collect_hf_corpus.py --dataset DATASET_ID --config CONFIG --split train \
      --revision IMMUTABLE_REVISION --text-field text --language all \
      --max-records 1000 --max-bytes 52428800 --seed 17 \
      --output /data/raw/SOURCE_ID.jsonl

The collector writes a sidecar containing the revision, record/byte counts and
SHA-256. It records license review as pending. Collection is not source
approval; review exact dataset terms, underlying content rights and attribution.

## 2. Balanced bilingual splits

    python scripts/stratify_bilingual_corpus.py --input /data/raw/*.jsonl \
      --output-dir /data/processed/v1 --max-docs-per-language 5000 \
      --zh-ratio 0.5 --train-ratio 0.96 --validation-ratio 0.02 --seed 17

The initial zh/en classifier uses Unicode script ratios. It is a heuristic and
requires a manually audited sample. Each language is split independently and
the manifest records actual language and per-split counts.

## 3. Existing filter, audit and freeze

Run the existing deduplication, quality filter and source-registry checks.
Keep source review pending until the exact revision and terms are reviewed.
The frozen release gate remains mandatory. Store raw corpus outside Git.

## 4. Tokenizer and actual token counts

Fit SentencePiece on train only:

    python scripts/train_tokenizer.py --input /data/processed/v1/train.jsonl \
      --model-prefix /data/tokenizer/agi-bilingual-16k --vocab-size 16384

Count train, validation and test with the trained tokenizer:

    python scripts/count_corpus_tokens.py --input /data/processed/v1/train.jsonl \
      /data/processed/v1/validation.jsonl /data/processed/v1/test.jsonl \
      --tokenizer /data/tokenizer/agi-bilingual-16k.model \
      --output /data/processed/v1/token-counts.json

Counts are SentencePiece pieces plus one EOS per document. Character counts
and byte estimates are not model token counts.

## 5. 10M-token pilot gate

Start the pilot only after source review, human language/quality audit, frozen
split hashes/counts, train-only tokenizer fitting, contamination checks and
actual per-split token counts are complete. The pilot is a systems gate, not
a capability milestone.
