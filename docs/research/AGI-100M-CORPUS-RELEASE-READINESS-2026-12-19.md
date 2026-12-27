# AGI-100M corpus release readiness — 2026-12-19

## Executive status

The current 2B-unit corpus quota contract is structurally valid and sums to 2,000,000,000 UTF-8 bytes, which equal tokenizer tokens only under the selected identity UTF-8 byte tokenizer (vocabulary 256). The plan audit reports 18 registered sources, 14 used sources, 0 approved sources, and 14 pending source approvals. The audit status is `valid_plan_pending_human_approvals`; `strict_approved` is false.

Formal corpus release and 100M pretraining remain at 0.

## Current 2B byte-token quota contract

| Category | Share | Target bytes / byte tokens |
|---|---:|---:|
| Chinese | 35% | 700,000,000 |
| English | 20% | 400,000,000 |
| Code | 15% | 300,000,000 |
| Math and logic | 10% | 200,000,000 |
| Science and technology | 10% | 200,000,000 |
| General web | 5% | 100,000,000 |
| Books and encyclopedia | 3% | 60,000,000 |
| Other | 2% | 40,000,000 |
| **Total** | **100%** | **2,000,000,000** |

Plan audit: 0 structural errors; category shares and allocation bytes both sum exactly to their targets. Source approval remains 0/14, so this is a valid allocation plan, not an approved release.

## Latest Chinese/science candidate pilot

Latest evidence: acquisition run [50437460114](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50437460114), assembled pilot artifact `17289576118`. This supersedes the earlier pilot snapshot below.

- 6/6 expected shards present and validated; no missing, empty, invalid, or unexpected shards.
- 44,000 raw records; 43,837 documents after NFKC plus collapsed-whitespace deduplication; 163 exact duplicates removed.
- Raw JSONL size: 232,668,383 bytes. This includes JSONL framing and metadata and is not a byte-token count.
- Human-audit sample: 180 rows, 30 per source/config stratum.
- All five human annotation fields are blank across all 180 rows: category, source relevance, language, quality, and notes.
- All six source license-review statuses remain `pending`.
- Five source/config strata are Chinese-oriented; the scientific-papers shard is an English/Latin-script science-tech source. Content category and language must remain separate labels.
- The six-source pilot does not include the separately registered `neuclir/csl` candidate.
- All six collection jobs and the assembly job completed successfully in run 50437460114. The assembled artifact reports `complete_candidate_sample_pending_human_rights_and_quality_review`; all six shards are present and validated.
- The source metadata records pinned revisions and declared dataset licenses, but every one of the six `license_review_status` values remains `pending`. Declared license metadata is not an approval decision.

## Latest integrated-mixture human audit

Latest evidence: sampling run [50437460128](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50437460128), audit artifact `17289435489`. This supersedes the earlier sample manifest below.

- Population: 846,685 documents.
- Sample: 600 rows across the existing 12 category × source × config strata.
- All 600 rows have blank human annotation fields: audited category, source relevance, language, quality, and notes.
- The refreshed audit report records 10,463 exact duplicates removed using NFKC plus collapsed-whitespace normalization; the deduplicated population remains 846,685.
- This is a sample manifest, not completed human review and not source approval.

## Tokenizer and snapshot reconciliation

The older integrated-mixture snapshot records 1,207,648,609 SentencePiece tokens against a 2B SentencePiece planning target. That historical figure must not be used as coverage for the current byte-token contract. The old snapshot and current quota audit have different counting units and are separate artifacts.

Before publishing corpus coverage, globally deduplicate the eligible approved text, then count it with the exact `identity_utf8_byte_v1` tokenizer used by the 100M model. Raw archive bytes, JSONL bytes, and SentencePiece token counts are not substitutes for that measurement.

## Release gates still open

1. Complete human review of the 600-row integrated sample and 180-row Chinese/science sample.
2. Complete source-by-source provenance, license, permitted-use, and upstream component review.
3. Record reviewer, review timestamp, license basis, permitted use, approval ID, and pinned content hash for every approved source.
4. Rebuild the globally deduplicated release from approved sources only.
5. Recount the exact release with the 256-byte identity tokenizer and emit category-level byte-token counts.
6. Verify the 2B target, category quotas, source manifest, and release SHA before training.

Until these gates pass, the corpus is candidate material and the formal 100M training run count remains 0.

## Evidence references

- Latest Chinese/science pilot: [Run 50437460114](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50437460114), artifact `17289576118`.
- Latest integrated-mixture audit: [Run 50437460128](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50437460128), artifact `17289435489`.
- Historical Chinese/science pilot: [Run 50349509495](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50349509495).
- Historical integrated-mixture audit: [Run 50349509549](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50349509549).
- Current byte-token plan audit: [10M architecture validation Run 50356797559](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50356797559).
- Prior SentencePiece quota snapshot: `corpus/mixture/quota-gap-snapshot-49121354289.v1.json`.
