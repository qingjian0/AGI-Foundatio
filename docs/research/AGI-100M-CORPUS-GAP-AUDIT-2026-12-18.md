# AGI-100M corpus gap and tokenizer reconciliation — 2026-12-18

## Executive result

The current integrated acquisition snapshot contains 1,207,648,609 project SentencePiece tokens against a 2,000,000,000-token planning target (60.38% nominal coverage). This snapshot is not the final curated corpus and is not approved for training. All sources in the snapshot remain pending rights review.

A separate 100M matched-family training contract uses an identity UTF-8 byte tokenizer (vocabulary 256). The SentencePiece acquisition counts below are therefore not interchangeable with the byte-token training budget. Re-tokenize the exact post-dedup eligible text with the byte tokenizer before claiming coverage against the 1,999,998,976-byte-token candidate training budget.

## Existing quota snapshot

Source: `corpus/mixture/quota-gap-snapshot-49121354289.v1.json`, generated from acquisition run 49121354289. Counting method: project SentencePiece token count including one EOS per document; category exact duplicates removed within that acquisition snapshot.

| Category | Target SPM tokens | Actual SPM tokens | Coverage | Gap / excess |
|---|---:|---:|---:|---:|
| zh-general | 640,000,000 | 79,813,135 | 12.47% | gap 560,186,865 |
| en-general | 360,000,000 | 108,544,337 | 30.15% | gap 251,455,663 |
| code | 240,000,000 | 153,993,689 | 64.16% | gap 86,006,311 |
| math-logic | 200,000,000 | 531,128,879 | 265.56% | excess 331,128,879 |
| science-tech | 200,000,000 | 49,143,730 | 24.57% | gap 150,856,270 |
| books-encyclopedia | 160,000,000 | 90,232,437 | 56.46% | gap 69,767,563 |
| education-tutorials | 100,000,000 | 104,882,957 | 104.88% | excess 4,882,957 |
| other-languages | 100,000,000 | 89,909,445 | 89.91% | gap 10,090,555 |
| **Total** | **2,000,000,000** | **1,207,648,609** | **60.38%** | **net growth 792,351,391** |

The snapshot reports 1,128,363,227 gross additional tokens needed before downsampling and 336,011,836 tokens above category quotas. The math overfill must not be treated as useful coverage for Chinese, science, English, or code.

## Audit sample evidence

### Existing mixture sample

- 846,685 documents in the sampled population after exact normalization/deduplication.
- 600 documents sampled across 12 category × source × config strata, 50 per stratum.
- All 600 rows have blank human annotation fields: audited category, source relevance, language, quality, and notes.
- The 12-stratum design includes one zh-general stratum (50 rows), four math-logic strata (200 rows), and two science-tech strata (100 rows). These are design allocations, not estimates of the corpus category proportions.
- A coarse script diagnostic (Han-character share among Han + ASCII alphabetic characters) shows a median of 98.0% for the zh-general sample and 0% for the other seven category groups. This is only a screening heuristic, not a language-identification model or human review.

### Chinese/science candidate pilot

- Six pinned candidate shards: 44,000 records and 232,668,383 raw JSONL bytes.
- Exact NFKC + collapsed-whitespace deduplication leaves 43,837 documents; 163 duplicates removed.
- A 180-row stratified sample has 30 rows per source/config stratum.
- In the coarse script diagnostic, all 150 rows from the five Chinese-oriented source strata have median Han share above 97%; all 30 scientific-papers rows have 0% Han share and are predominantly Latin-script.
- The scientific-papers shard belongs to science-tech by content category, not Chinese by language. Keep `content_category` and `language` as independent fields.
- The 232,668,383 raw JSONL bytes are not a tokenizer count. JSON framing, metadata, and text encoding mean they cannot be directly subtracted from the zh token gap.

All six candidate source license-review statuses are pending. The 180-row sample annotation fields are blank. The candidate pilot is not a training corpus.

## Decisions and implementation gates

1. Keep category and language as separate labels. A document can be science-tech + English, or science-tech + Chinese.
2. Prioritize acquisition work by the largest planning gaps: zh-general, en-general, science-tech, code, then books-encyclopedia. Preserve the existing math excess for later quality review and controlled downsampling; do not acquire more math merely to increase the raw total.
3. Add Chinese scientific sources as a distinct acquisition track. Do not relabel English scientific papers as Chinese.
4. Complete human annotation of the 600-row integrated-mixture sample and 180-row Chinese-source sample before calibrating quality filters or estimating source quality.
5. Review rights at dataset, upstream component, and document/work level. Declared dataset-card metadata and public accessibility do not approve the underlying records.
6. Run global exact/near deduplication across the old corpus and six candidate shards; retain provenance and source hashes.
7. Retokenize eligible post-dedup text with the exact tokenizer used by the selected training contract. Publish per-language × content-category byte-token counts and split isolation evidence.
8. Keep formal training disabled until the post-dedup manifest, source approvals, quality review, contamination checks, and tokenizer-hash pins agree.

## Evidence boundary

This report reconciles existing machine-generated snapshots and deterministic sample diagnostics. It does not provide human quality labels, legal approvals, a final 2B-token corpus, or evidence of formal model training.


## Tokenizer/model contract reconciliation — 2026-12-19

A source-level check found two separate 100M paths; their units must remain distinct until one is selected:

| Path | Model/tokenizer | Count unit |
|---|---|---|
| PR #30 AGI100MLM | Default vocabulary 16,384; SentencePiece BPE | SentencePiece pieces + one EOS per document |
| PR #47 four-family references | Vocabulary 256; UTF-8 bytes mapped directly to token IDs | UTF-8 bytes / byte tokens |
| 129,600-parameter Foundation lane | scripts/train_byte_lm.py, Foundation Candidate A/B | Raw UTF-8 bytes; this is not the 100M trainer |

Track A's scripts/count_corpus_tokens.py, scripts/encode_corpus.py, and scripts/pretrain_lm100m.py form a SentencePiece pipeline. The earlier 1,207,648,609 pieces-plus-EOS snapshot belongs to that unit. The PR #47 audit's 2,000,000,000 UTF-8-byte target belongs to the separate byte-token family track. Neither number can be copied into the other track.

The older PR #30 configuration configs/mixture/agi-100m-v1.json uses 32/18/12/10/10/8/5/5 weights across its legacy categories. The newer PR #47 byte-plan audit uses 35/20/15/10/10/5/3/2. These are separate candidate policies; the newer proportions must not be treated as if they had already been applied to the old SentencePiece acquisition snapshot.

A complete cross-track contract table and reconciliation sequence are recorded in docs/research/AGI-100M-TRAINING-CONTRACT-RECONCILIATION-2026-12-19.md. Formal training remains at zero; all 14 active byte-plan source approvals remain pending.


## Repeat acquisition and annotation-status verification — 2026-12-18

A repeat six-source collection completed successfully in Chinese-source pilot Run **50323698320**, artifact **17244565467**. The assembled archive revalidates:

- 6/6 expected source shards present and valid; no missing, empty, invalid, or unexpected shard.
- 44,000 raw records; 43,837 documents after exact NFKC + collapsed-whitespace deduplication; 163 exact duplicates removed.
- 232,668,383 raw JSONL bytes across the six source shards. These bytes include JSONL framing and source metadata and are not byte-token counts.
- 180 stratified human-audit rows, 30 per source/config stratum.
- All six source review statuses remain pending; none is approved for formal pretraining.
- The 180-row audit annotation columns (audited category, source relevance, language, quality, notes) remain blank.
- The English/Latin-script scientific-papers shard remains categorized as science-tech content, not Chinese-language content.

A repeat integrated-mixture sample completed in Run **50323698244**, artifact **17238558813**:

- Population: 846,685 documents.
- Sample: 600 rows across the existing category × source × config strata.
- Status: sample manifest only, pending human review.
- Audited category, source relevance, language, quality, and audit notes remain blank for all 600 rows.

These repeat runs confirm that the acquisition and reproducible sampling pipelines complete, but they do not close human audit or rights review. The pilot is not globally re-tokenized with either the SentencePiece model or the 256-byte identity tokenizer, and the raw archive byte count must not be reported as training-token coverage.

Evidence:
- [Repeat Chinese-source candidate pilot Run 50323698320](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50323698320)
- [Repeat acquired-mixture audit sampling Run 50323698244](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50323698244)
