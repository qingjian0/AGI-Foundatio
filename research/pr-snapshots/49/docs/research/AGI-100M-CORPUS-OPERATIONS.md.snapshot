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

## 2A. Expanded acquisition batch (5,000 records per source)

The next collection batch keeps the same immutable dataset revisions and seed
but raises each source cap from 500 to 5,000 records and 500 MiB. This yields
up to 15,000 raw records (5,000 zh Wikipedia, 5,000 en Wikipedia, 5,000
FineWeb-Edu English). The deterministic bilingual selector caps the balanced
working set at 5,000 documents per language (up to 10,000 selected documents).
The workflow performs metadata/text audit, writes the language-disagreement
audit, builds 96/2/2 per-language splits, fits SentencePiece on train only,
counts actual tokens, and uploads the batch artifact. The run is still a
pending-review acquisition batch; reaching 10M measured tokens does not waive
the source-review, human-audit, contamination, or freeze gates in section 5.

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
validation, and 10 per language for test. In the latest repeatable run, source metadata disagreed with the Unicode
heuristic on 18 zh Wikipedia records (16 classified heuristically as en, 2 as
other); these are retained for manual audit, not silently relabeled. The audit
now reports within-source exact duplicates and cross-source NFKC/whitespace-
normalized exact duplicate groups separately. Treat these as sample-only
measurements, not corpus-wide deduplication results.

All sampled source records remain license_review_status=pending. Do not use
this sample as release-approved training data until dataset terms, underlying
content rights, attribution, and source-specific restrictions are reviewed.

## 2B. Expanded acquisition results (run 48503844139)

The 5k-per-source batch completed successfully on the pinned revisions:
- Raw acquisition: 5,000 zh Wikipedia + 5,000 en Wikipedia + 5,000 FineWeb-Edu en = 15,000 records.
- Each source had zero within-source exact duplicate texts; document IDs were
  present on all 5,000 records in each source. Cross-source NFKC/whitespace
  normalized exact duplicate groups: 0.
- Source metadata / Unicode heuristic disagreement: 239 zh Wikipedia records
  (182 heuristic-en, 57 heuristic-other). These records are retained in
  `processed/language-disagreement-audit.jsonl` for human review.
- Deterministic selection: 5,000 zh + 5,000 en = 10,000 documents.
  Train: 4,800 per language; validation: 100 per language; test: 100 per
  language.
- Tokenizer fit: BPE 16,384, byte fallback; 9,600 train documents became
  9,824 UTF-8-byte-bounded chunks, and SentencePiece preprocessed all 9,824.
  Tokenizer SHA-256:
  `f3634fe460d204d679d5d5365df94c7e99137d5a6b90a05b0bf30ba20dc9668f`.
- Actual measured tokens (SentencePiece pieces plus EOS per document):
  train 9,658,589; validation 201,794; test 221,683; total 10,082,066.
- Token distribution: zh 5,532,192 (54.9%); en 4,549,874 (45.1%).
  By source: Wikimedia 7,062,879; FineWeb-Edu 3,019,187.
- Processed text: 24,952,733 characters across 10,000 selected documents.

This batch crosses the 10M-token *measurement* threshold and validates the
expanded collection/split/tokenizer/count pipeline. It does not pass the
release gate: all 15,000 raw records still carry
`license_review_status=pending`; the 239 language disagreements need review,
and contamination, privacy/sensitive-data, quality, and source-rights audits
remain outstanding. The tokenizer and splits are provisional until those
checks and hash freeze are complete.

## 3. Existing filter, audit and freeze

Run the existing deduplication, quality filter and source-registry checks.
Keep source review pending until the exact revision and terms are reviewed.
The frozen release gate remains mandatory. Store raw corpus outside Git.

## 4. Tokenizer and actual token counts

Fit SentencePiece on train only. Long documents are normalized and split into
whitespace-aware chunks (default 32,768 UTF-8 bytes) before SentencePiece input;
the default SentencePiece maximum sentence length is 65,536. Chunk limits are
byte-aware so CJK and other multibyte text cannot exceed the sentence cap merely
because the character count is small. CI includes a 4-byte Unicode long-document
integration test and asserts that every chunk is preprocessed:

    python scripts/train_tokenizer.py --input /data/processed/v1/train.jsonl \
      --model-prefix /data/tokenizer/agi-bilingual-16k --vocab-size 16384

Count train, validation and test with the trained tokenizer:

    python scripts/count_corpus_tokens.py --input /data/processed/v1/train.jsonl \
      /data/processed/v1/validation.jsonl /data/processed/v1/test.jsonl \
      --tokenizer /data/tokenizer/agi-bilingual-16k.model \
      --output /data/processed/v1/token-counts.json

Counts are SentencePiece pieces plus one EOS per document. Character counts
and byte estimates are not model token counts.

Tokenizer fitting reports source-document and chunk counts. The initial
character-bounded implementation had 965 chunks but SentencePiece preprocessed
only 961; inspection showed the need to enforce the limit in UTF-8 bytes. The
byte-bounded implementation now reports 982 chunks and SentencePiece confirms
"preprocessed 982 sentences"—all generated chunks reached tokenizer training.
The original pre-chunking pilot had skipped 118 of 960 training documents.

Latest bounded pilot measurement (BPE 16,384, byte fallback, 32,768-byte chunks,
65,536 SentencePiece sentence cap; tokenizer SHA-256
`746049d13fa870e90cb9156a71425c84d23cd202afbdd4eaf11690ac9ee2bc18`):
- Train: 926,617 tokens
- Validation: 25,243 tokens
- Test: 49,048 tokens
- Total: 1,000,908 tokens across 1,000 documents and 2,493,159 characters
- By language: zh 571,869; en 429,039 tokens
- By source: Wikimedia 718,192; FineWeb-Edu 282,716 tokens

Counts include one EOS per document. A 50:50 document split is not a 50:50
token split: this sample is approximately 57.1% zh and 42.9% en by tokens.
The preceding character-bounded run counted 1,005,055 tokens with a different
tokenizer; the difference reflects tokenizer fitting, not corpus-size change
or model quality. This is still a 1,000-document bounded pilot, not the
10M-token pilot.

## 5. 10M-token pilot gate

Start the pilot only after source review, human language/quality audit, frozen
split hashes/counts, train-only tokenizer fitting, contamination checks and
actual per-split token counts are complete. The pilot is a systems gate, not
a capability milestone.


## Independent audit of the 5k expansion artifact (run 48541007551)

The uploaded artifact `agi-100m-corpus-expansion-5k` (artifact ID `16402009332`) was independently inspected after extraction:

- The raw shard sidecars report 5,000 records each for zh Wikipedia, en Wikipedia, and FineWeb-Edu en (15,000 total).
- The balanced processed corpus contains 9,600 train, 200 validation, and 200 test records. All 10,000 document IDs are present and unique; no document-ID or normalized exact-text overlap was found across the three splits.
- Measured SentencePiece counts are 9,658,589 train, 201,794 validation, and 221,683 test tokens (10,082,066 total). The artifact's tokenizer SHA-256 is `4f6afe96002a814ac9c5add360ccbd2021962c6b4f543c5630841fe57bafe696`.
- Train records by source: 7,221 Wikimedia and 2,379 FineWeb-Edu. Token counts by source: 7,062,879 Wikimedia and 3,019,187 FineWeb-Edu. Token counts by language: 5,532,192 zh and 4,549,874 en.
- All 10,000 processed records retain `primary_category=unspecified`; the sample is therefore not yet a validated category-balanced training mixture. In the 9,600-record train split, 3,057 texts are shorter than 300 characters and 616 are shorter than 100 characters.
- The source-metadata/Unicode-heuristic disagreement audit contains 239 zh-source records (182 predicted en and 57 predicted other). They remain in the audit file; source metadata was used for language stratification.
- Raw source sidecars still mark every source `license_review_status=pending`. The artifact is a measured acquisition pilot, not an approved corpus release.

This independent audit complements the workflow's own report. It does not replace source-rights review, human quality labeling, privacy review, or contamination checks.


## SimHash performance optimization (2026-12-10)

- Replaced the 64 per-feature Python vote updates with a bit-sliced accumulator. The implementation preserves the same 64-bit character 3-gram SimHash definition and threshold semantics; a regression test compares optimized fingerprints with the legacy implementation on empty, short, repeated, multiline, and mixed Chinese/English text.
- Local microbenchmark on one 94,500-character mixed Chinese/English sample: legacy implementation 0.620 s; bit-sliced implementation 0.131 s (about 4.7x faster). Both produced fingerprint `6f6bddd9234a4631`.
- This is a single-document microbenchmark, not end-to-end corpus throughput. The large curation workflow must still complete before reporting real dataset throughput or deduplication rates.
- The optimized curation run is workflow 48549744427, pinned to commit `f9f3b96dd2a0e62058371570d2fb83730760824f`. It completed privacy quarantine/source-registry construction and entered exact/near deduplication; token counting and audit outputs are pending.

## 6. Acquired-corpus curation run 48709244802 (2026-12-11)

The completed provisional candidate is available from [workflow run 48709244802](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48709244802).

- Training candidate artifact: `agi-100m-curated-candidate-v1`, artifact ID `16493425651`, 2,061,282,550 bytes.
- Audit/provenance artifact: `agi-100m-audit-pack-v1`, artifact ID `16492756772`, 3,601,369 bytes.
- Candidate documents: 1,538,260 (train 1,507,332; validation 15,480; test 15,448).
- Actual SentencePiece tokens: train 1,530,582,625; validation 15,457,773; test 15,920,601; total 1,561,960,999.
- Tokenizer SHA-256: `f3634fe460d204d679d5d5365df94c7e99137d5a6b90a05b0bf30ba20dc9668f`.
- Split SHA-256: train `6df4094d2bd16f8adb948ddbca2d33a6b58f75d08d031c4746d7ecb64278c672`; validation `c296076a9316dee250e946f38b15e0833bc0708db8ce3e89118ab8b887f3a0e2`; test `c8a47e6a6372209b9da69430d7cec9c96cf30a529412591afd6966ef8bf12cc1`.

The stratified audit sample contains 711 records from 17 predicted-language × predicted-domain strata (seed 17, cap 50 per stratum). Each sample carries the stratum population/sample expansion weight. The sample is not a random unweighted estimate of the overall corpus; evaluate labels with the population-weighted metrics in `scripts/evaluate_corpus_labels.py`. The audit sheet is `AGI-100M-human-audit-worksheet-v2.xlsx`; human labels remain outstanding.

Language token estimates from the current heuristic labels are English 78.85%, Chinese 16.10%, mixed zh/en 4.95%, and other/mixed below 0.1% each. These are independent of the domain/category labels and must not be conflated with the `zh-general` category share.

The current contamination screen adds an exact-only normalized SHA-256 mode to avoid building a large shingle index over the full 1.53B-token train split. Workflow [48736569096](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48736569096) screens three deterministic seeds of the project's five synthetic cognitive task families (train and OOD prompts, 7,680 examples total). This is a narrow internal check only; it does not scan external public benchmarks or detect paraphrase/semantic contamination. External benchmark suites, privacy review beyond the current email/private-IP/credential regex, human labels, and all source-rights decisions remain release blockers.

The candidate remains provisional: `release_ready=false`. No train manifest or source license status is promoted by the presence of the artifacts.


## 6. Corpus-scale streaming token encoding

The default `--storage-format torch` remains for backward-compatible small-corpus workflows. For a large train split, write a disk-backed signed-int32 stream instead:

```bash
python scripts/encode_corpus.py \
  --input /data/processed/v1/train.jsonl \
  --input-format jsonl \
  --tokenizer /data/tokenizer/agi-bilingual-16k.model \
  --storage-format raw-int32 \
  --output /data/tokens/train.i32 \
  --manifest /data/tokens/train.manifest.json
```

This mode encodes one document at a time, appends its token IDs and EOS directly to a little-endian int32 file, and writes token offsets to the JSONL document index. Python memory is bounded by the current document rather than the full corpus. The manifest records token count, file bytes, min/max token IDs, file SHA-256, tokenizer SHA-256, input SHA-256 values, and index SHA-256.

Train directly from the mapped token file:

```bash
python scripts/pretrain_lm100m.py \
  --tokens /data/tokens/train.i32 \
  --tokens-format raw-int32 \
  --token-manifest /data/tokens/train.manifest.json \
  --checkpoint /data/checkpoints/agi-100m.pt \
  --steps 1000 --batch-size 8 --sequence-length 2048
```

The pretraining runner maps the raw int32 file through `torch.from_file`; it does not deserialize the entire corpus into a resident Python list or tensor. It validates file size and the manifest's token-ID range without rescanning the entire mapped corpus. Add `--verify-token-sha256` when a full sequential integrity pass is required. Validation token files can also use raw-int32 with `--validation-tokens-format raw-int32` and `--validation-token-manifest`. The current trainer still samples random windows and is not yet a distributed or streaming-shuffle production trainer.
