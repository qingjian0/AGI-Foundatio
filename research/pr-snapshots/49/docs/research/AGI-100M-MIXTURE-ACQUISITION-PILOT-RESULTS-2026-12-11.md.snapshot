# Eight-category corpus acquisition pilot — 2026-12-11

## Run and outcome

- Workflow: [48792648033](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48792648033)
- Result: success; all eight category collection jobs and assembly completed.
- Documents: 26,000
- SentencePiece tokens including EOS: 62,039,108
- Categories: 8/8 non-empty
- Tokenizer: pinned project bilingual 16k SentencePiece model
- Audit schema: `agi-mixture-acquisition-audit-v2`
- Status: `sample_pending_quality_and_rights_review`
- The target weights are reporting-only in this acquisition workflow; no token quota balancing is performed here.

## Actual token mix

| Category | Documents | Actual tokens | Actual token share | Target share | Gap |
|---|---:|---:|---:|---:|---:|
| zh-general | 5,000 | 5,532,192 | 8.92% | 32% | -23.08 pp |
| en-general | 3,000 | 2,952,405 | 4.76% | 18% | -13.24 pp |
| math-logic | 3,000 | 809,748 | 1.31% | 10% | -8.69 pp |
| code | 3,000 | 7,614,316 | 12.27% | 12% | +0.27 pp |
| science-tech | 3,000 | 34,290,425 | **55.27%** | 10% | **+45.27 pp** |
| books-encyclopedia | 3,000 | 1,792,922 | 2.89% | 8% | -5.11 pp |
| education-tutorials | 3,000 | 6,004,223 | 9.68% | 5% | +4.68 pp |
| other-languages | 3,000 | 3,042,877 | 4.90% | 5% | -0.10 pp |
| **Total** | **26,000** | **62,039,108** | **100%** | **100%** | — |

The L1 distance between actual and target token shares is 1.0045 (100.45 percentage points). Equal document counts do not create a balanced token mixture. Science-tech documents are much longer and contribute 55.27% of all tokens, while Chinese general contributes only 8.92%.

This is an acquisition sample, not a training mixture. It must not be described as meeting the project's target distribution.

## Exact deduplication and provenance

The aggregate contains 25,997 unique content hashes among 26,000 records:
- 3 exact duplicates in en-general.
- 0 within-shard exact duplicates in the other seven categories.
- 0 cross-shard content-hash overlaps.
- All 26,000 records have a `content_sha256` field.
- The collector now preserves source record IDs when available and falls back to the content hash for stable document identity.
- Text character and UTF-8 byte counts are recorded per document.

These are exact-hash findings only. Near-duplicate, semantic-duplicate, benchmark-contamination, privacy, and record-quality checks remain separate gates.

## Language metadata finding

The collector now normalizes `source_language` to one string and preserves the full source tag set in `source_languages`.

The HPLT other-languages shard contains 3,000 multilingual records. Every record includes `eng_Latn`; additional frequent tags include `swh_Latn` (2,638 documents), `yor_Latn` (1,213), `vie_Latn` (850), and `ind_Latn` (327). This is multilingual/parallel content, not 3,000 monolingual non-English documents.

Language tags are orthogonal to the exclusive source-category label. The other-languages category contributes 4.90% of sample tokens, but its documents also contain English. Do not add its English tags to the en-general category's token count without segment-level language attribution, or tokens will be double-counted.

## Source and schema corrections

The first parallel acquisition attempt used Dolma's `common_pile_wiki` config and failed because a nested `meta.dump_url` field did not match the dataset's inferred schema. The source was changed to the pinned `wikimedia/wikipedia` `20231101.en` config; the corrected eight-category run succeeded.

The assembly audit was also corrected:
- a file existing on disk no longer counts as a present category if it has zero documents or zero tokens;
- `all_eight_categories_present` requires all eight non-empty shards;
- actual token share and target-share gap are reported per category;
- the report explicitly marks target weights as reporting-only.

## Rights and release state

All eight categories remain `pending` source/record review. The science-tech source's declared license is unknown. No source is approved for training by this sample workflow.

The current audit is therefore a measurement artifact, not a release approval or a training-ready corpus.

## Next steps

1. Implement token-budgeted category selection using actual SentencePiece counts; document-count quotas are insufficient.
2. Acquire more zh-general, en-general, math-logic, and books-encyclopedia tokens; reduce the science-tech contribution during mixture assembly.
3. Keep source category and language labels orthogonal; preserve multilingual tag sets and avoid double-counting.
4. Run record-level rights review, human quality audit, privacy screening, and benchmark contamination checks.
5. Freeze a new corpus version only after token shares, source permissions, deduplication, and split leakage have been audited.

**Decision:** the acquisition pipeline is operational for eight categories, but the sample is heavily token-skewed and all source rights remain pending. It is not ready for 100M pretraining.


## 2026-12-14 deterministic token-gap calculation

The acquisition audit's actual SentencePiece token counts are now passed directly to scripts/plan_mixture_rebalance.py after deduplicated tokenization. The resulting mixture-rebalance-plan.json is an arithmetic-only planning artifact; it does not select or alter training documents.

For the 2026-12-11 62,039,108-token acquisition sample, the fixed 2B targets imply:
- Current budget coverage: 3.101955%.
- Additional tokens needed before any downsampling: 1,937,960,892.
- Existing tokens above any category quota: 0.
- Largest absolute candidate-sample deficits: zh-general 634,467,808; en-general 357,047,595; math-logic 199,190,252; code 232,385,684; science-tech 165,709,575; books-encyclopedia 158,207,078; education-tutorials 93,995,777; other-languages 96,957,123.

These gaps describe the small acquisition pilot only. They are not deficits computed from the full 1.562B-token corpus, and they do not establish net-new deduplicated tokens from candidate sources.


## 2026-12-14 completed 11-shard expansion audit

GitHub Actions run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/49206377731

All 11 collection jobs completed successfully, the assembly audit and token rebalance plan passed, and the combined expansion artifact was uploaded (artifact ID 16714964372, 1,505,741,550 bytes). The pinned tokenizer was used after NFKC/whitespace exact deduplication over the prior eight-category snapshot plus the new expansion shards.

The actual SentencePiece count bound to this run is 1,207,648,609 tokens, or 60.38243% of the 2B target. Category results:

| Category | Actual tokens | Target | Actual share | Gap / excess |
|---|---:|---:|---:|---:|
| zh-general | 79,813,135 | 640,000,000 | 6.61% | 560,186,865 gap |
| en-general | 108,544,337 | 360,000,000 | 8.99% | 251,455,663 gap |
| math-logic | 531,128,879 | 200,000,000 | 43.98% | 331,128,879 excess |
| code | 153,993,689 | 240,000,000 | 12.75% | 86,006,311 gap |
| science-tech | 49,143,730 | 200,000,000 | 4.07% | 150,856,270 gap |
| books-encyclopedia | 90,232,437 | 160,000,000 | 7.47% | 69,767,563 gap |
| education-tutorials | 104,882,957 | 100,000,000 | 8.68% | 4,882,957 excess |
| other-languages | 89,909,445 | 100,000,000 | 7.45% | 10,090,555 gap |

The arithmetic-only plan therefore reports:
- Additional tokens needed across under-quota categories before downsampling: 1,128,363,227.
- Existing tokens above category quotas: 336,011,836 (math-logic plus education-tutorials).
- Net growth to the 2B target after quota-aware downsampling: 792,351,391.

This proves why the old “add more data uniformly” approach is wrong: the current sample has an excessive math share and still lacks substantial Chinese and science tokens. The plan is not a training selection; actual category labelling, source rights, privacy and human quality review remain independent release gates.
