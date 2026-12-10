# AGI-100M corpus operations

## 1. Bounded acquisition

Install optional data dependencies with `pip install -e '.[data]'`. Pin the
Hugging Face dataset to an immutable commit SHA. The collector streams records
and enforces both record and byte limits; do not download a full dataset.

Verified dataset repository revisions at the time of this run:
- `wikimedia/wikipedia`: `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`
- `HuggingFaceFW/fineweb-edu`: `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`

The Dataset Viewer sample confirms that Wikipedia configs expose `id`, `url`,
`title`, and `text`, but no language column. Set `--source-language` from
the selected config; do not pass a nonexistent language field. FineWeb-Edu
exposes `id`, `url`, `language`, and `text`; use its language column for
filtering and preserve the row language.

Example first-pass collection (500 records per source, 50 MiB cap each):

    python scripts/collect_hf_corpus.py --dataset wikimedia/wikipedia \
      --config 20231101.zh --split train --revision b04c8d1ceb2f5cd4588862100d08de323dccfbaa \
      --source-language zh --max-records 500 --max-bytes 52428800 --seed 17 \
      --output /data/raw/wikipedia-zh.jsonl

    python scripts/collect_hf_corpus.py --dataset wikimedia/wikipedia \
      --config 20231101.en --split train --revision b04c8d1ceb2f5cd4588862100d08de323dccfbaa \
      --source-language en --max-records 500 --max-bytes 52428800 --seed 17 \
      --output /data/raw/wikipedia-en.jsonl

    python scripts/collect_hf_corpus.py --dataset HuggingFaceFW/fineweb-edu \
      --config sample-10BT --split train --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 \
      --language-field language --language en --source-language en \
      --max-records 500 --max-bytes 52428800 --seed 17 \
      --output /data/raw/fineweb-edu-en.jsonl

The collector writes a sidecar with revision, counts, byte size and SHA-256.
Each record retains document ID, original URL, title, language, dataset
provenance, and the dataset repository's declared license identifier. The
current repository cards declare `CC-BY-SA-3.0` and `GFDL` for Wikimedia
Wikipedia, and `ODC-BY` for FineWeb-Edu. This is provenance metadata, not a
legal determination about every underlying document. Source review remains
pending; review exact dataset terms, underlying content rights, attribution,
share-alike/database obligations, and any source-specific exceptions before
promoting records to an approved training corpus.

## 2. Balanced bilingual splits

    python scripts/stratify_bilingual_corpus.py --input /data/raw/*.jsonl \
      --output-dir /data/processed/v1 --max-docs-per-language 5000 \
      --zh-ratio 0.5 --train-ratio 0.96 --validation-ratio 0.02 --seed 17

The splitter prefers the source_language field (zh/en aliases) when present.
It still computes the Unicode script-ratio heuristic and records disagreements
in each record and the manifest. When source metadata is absent, the heuristic
is used. Each language is split independently and the manifest records source
counts, heuristic counts, disagreement counts, and actual per-split counts.

The first bounded pilot contained 1,500 records: 500 zh Wikipedia, 500 en
Wikipedia, and 500 en FineWeb-Edu. The deterministic 50:50 selection produced
500 zh and 500 en records: 480 per language for train, 10 per language for
validation, and 10 per language for test. The source metadata disagreed with
the heuristic for 13 zh Wikipedia records (12 classified heuristically as en,
one as other); these are retained for manual audit, not silently relabeled.
The pilot audit reported zero within-source exact duplicate texts and zero
cross-source normalized exact duplicates. These figures describe only this
bounded sample, not a corpus-wide deduplication result.

All sampled source records remain license_review_status=pending. Do not use
this sample as release-approved training data until dataset terms, underlying
content rights, attribution, and source-specific restrictions are reviewed.

## 3. Existing filter, audit and freeze

Run the existing deduplication, quality filter and source-registry checks.
Keep source review pending until the exact revision and terms are reviewed.
The frozen release gate remains mandatory. Store raw corpus outside Git.

## 4. Tokenizer and actual token counts

Fit SentencePiece on train only. Long documents are normalized and split into
whitespace-aware chunks (default 32,768 characters) before SentencePiece input;
the default SentencePiece maximum sentence length is 65,536. CI includes a long
document integration smoke test and asserts that multiple chunks are consumed:

    python scripts/train_tokenizer.py --input /data/processed/v1/train.jsonl \
      --model-prefix /data/tokenizer/agi-bilingual-16k --vocab-size 16384

Count train, validation and test with the trained tokenizer:

    python scripts/count_corpus_tokens.py --input /data/processed/v1/train.jsonl \
      /data/processed/v1/validation.jsonl /data/processed/v1/test.jsonl \
      --tokenizer /data/tokenizer/agi-bilingual-16k.model \
      --output /data/processed/v1/token-counts.json

Counts are SentencePiece pieces plus one EOS per document. Character counts
and byte estimates are not model token counts.

Tokenizer fitting reports source-document and chunk counts. Chunking prevents
SentencePiece's default 4,192-character sentence cap from silently skipping
long documents; it does not imply every chunk contributes equally to BPE
merges. The first tokenizer pilot previously skipped 118 of 960 training
documents under the old default and must be regenerated with the chunked path.

The regenerated bounded pilot tokenizer (SentencePiece 0.2.1, BPE 16,384,
byte fallback) consumed all 960 train documents as 966 chunks; maximum chunk
length was 32,767 characters, with no empty documents skipped. Actual counts
including one EOS per document were: train 481,845; validation 8,672; test
23,995 (514,512 total). The earlier tokenizer produced 530,927 / 9,100 /
24,884 respectively. These differences reflect a changed tokenizer fit and
must not be interpreted as changes in corpus size or model quality. This is
still a 1,000-document bounded pilot, not the 10M-token training corpus.

## 5. 10M-token pilot gate

Start the pilot only after source review, human language/quality audit, frozen
split hashes/counts, train-only tokenizer fitting, contamination checks and
actual per-split token counts are complete. The pilot is a systems gate, not
a capability milestone.
