# FineWeb2 Chinese shard diagnostic — 2026-12-19

## Evidence identity

- PR #30 branch: `research/agi-100m-from-scratch-v1`
- Base HEAD for this diagnostic: `75bb5e8327b0de0db52aece3dbb16c6c4055b01f`
- Current rerun: [Chinese/science source candidate pilot run 50455263121](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455263121)
- Successful shard job: `fineweb2-cmn`, job `155682284474`
- Artifact: `17296089297`, `chinese-source-candidate-fineweb2-cmn`
- Dataset: `HuggingFaceFW/fineweb-2`, config `cmn_Hani`, split `train`
- Pinned revision: `af9c13333eb981300149d5ca60a8e9d659b276b9`

## Collection and integrity

- Records emitted: 10,000
- Empty records: 0
- Within-shard unique content hashes: 10,000 / 10,000
- JSONL artifact bytes: 52,852,540
- Sum of UTF-8 text payload bytes: 40,891,966
- Source-language field: `cmn` for all 10,000 records
- Script field: `Hani` for all 10,000 records
- Filtered out by minimum language score: 352
- Collection filter: language `zh`, minimum language score 0.9
- Declared license: ODC-BY; license review remains pending.

The JSONL artifact byte count includes JSON structure, metadata, identifiers, and escaped text. It is not the sum of raw text payload bytes and neither value is a tokenizer-token count.

## Length distribution

Character counts over the 10,000 emitted text fields:

| Statistic | Characters |
|---|---:|
| Minimum | 101 |
| Median | 971 |
| Mean | 1,475.7 |
| 95th percentile | 4,122 |
| Maximum | 135,409 |

The long tail is material: at least one emitted document exceeds 135k characters. Preserve document boundaries and evaluate long-document segmentation, truncation, and sample weighting before tokenization. Do not silently treat each JSONL row as a uniform training example.

## Initial content diagnostics

The shard is language-filtered Chinese content, but it is not yet a manually quality-approved corpus. The inspected sample contains a mixture of simplified and traditional Chinese, web articles, policy/information pages, literary text, promotional content, and short snippets. Language/script metadata alone does not establish educational value, factual quality, originality, or category suitability.

All records still carry `license_review_status=pending`. The source-level declared ODC-BY label is not a completed rights review and does not establish approval of underlying third-party works.

## Relation to the six-source pilot

The previously completed six-source pilot (run `50450289518`) recorded 44,000 raw candidates across six pinned shards, 163 duplicate rows removed, and 43,837 records in its audit population. Its 180-row audit sample had verified text hashes but all five human annotation fields blank. This shard rerun is not a new assembled six-source release and must not be added to the previous 44,000 count as a distinct corpus population without cross-run and cross-source deduplication.

The current rerun `50455263121` has one of six source jobs completed at the time of this report; the other five jobs have not all completed. Do not infer a full rerun success from this one shard.

## Decision and next checks

Retain this shard as a pinned candidate. Before any promotion:
1. complete source-rights review for the exact dataset revision/config and upstream component terms;
2. run document-level human quality/category/language review;
3. deduplicate against all other candidate shards and the frozen integrated corpus;
4. apply a documented long-document policy;
5. tokenize with the canonical SentencePiece tokenizer and report actual token counts;
6. preserve document provenance and split isolation in the release manifest.

No corpus release or formal AGI-100M pretraining is established by this diagnostic.
