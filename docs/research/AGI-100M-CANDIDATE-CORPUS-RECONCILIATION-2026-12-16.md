# AGI-100M Candidate Corpus Reconciliation — 2026-12-16

## Executive result

This report reconciles the newest source-candidate pilot and the current acquired-mixture audit. It deliberately separates two different audit populations and does not treat either sample manifest as human-reviewed data.

- Research branch: `research/agi-100m-from-scratch-v1`
- Commit under test: `6ed3a5ce5225ec00428c18cf31630715e8402eab`
- Candidate pilot workflow: [49726626855](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49726626855)
- Acquired-mixture human-audit workflow: [49726626932](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49726626932)
- Foundation validation: [49726626835](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49726626835) — success
- Parameter-matched copy lookup controls: [49726626940](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49726626940) — success

## 1. New Chinese/science candidate pilot

The pilot expected six shards but produced five. The CC-zh collection step was cancelled before its collection/upload step; the assembler therefore marked the artifact incomplete. This is a partial candidate package, not a completed six-source pilot.

| Shard | Documents | Bytes | Declared license | Review |
|---|---:|---:|---|---|
| FineWeb2-CMN | 10,000 | 52,798,607 | ODC-BY | pending |
| FineWeb2-HQ-CMN | 10,000 | 51,588,513 | ODC-BY | pending |
| Ultra-FineWeb-ZH | 10,000 | 47,620,432 | Apache-2.0 | pending |
| ChineseWebText2.0-HighQuality | 10,000 | 36,264,161 | Apache-2.0 | pending |
| Scientific Papers 3 | 2,000 | 37,178,134 | CC-BY-4.0 | pending |
| CC-zh | 0 | 0 | unresolved in this run | not collected |

Raw total: **42,000 documents**, **225,449,847 bytes**. The five present shards were validated against their pinned revisions and SHA-256 sidecars. Their combined artifact is [16968053842](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49726626855).

### Exact deduplication independently rechecked

Normalization: Unicode NFKC, collapse whitespace, trim, then SHA-256.

| Duplicate origin | Duplicate rows removed |
|---|---:|
| Scientific Papers 3 within-source | 154 |
| ChineseWebText2.0 within-source | 8 |
| ChineseWebText2.0 ↔ Ultra-FineWeb cross-source | 1 |
| **Total** | **163** |

- Raw rows: 42,000
- Unique normalized documents: **41,837**
- Cross-source duplicate rows: **1**
- The above is exact normalized-text deduplication only. It is not semantic or near-duplicate deduplication and has not been compared against the prior 846,685-document acquired mixture.

The pilot's own candidate summary reports the same 42,000 → 41,837 count and status `partial_candidate_sample_incomplete_sources`.

## 2. Keep the two audit populations separate

### A. New candidate-pilot audit

The pilot package contains a 150-row audit sample from the 41,837-document deduplicated population:

- 5 strata, cap 30 per stratum.
- 150 sampled rows.
- Source/config population and sampling weights recorded.
- All annotation fields remain blank.
- Audit status: `sample_manifest_only_pending_human_review`.

This sample only describes the five candidate shards. It is not the acquired-mixture audit.

### B. Acquired-mixture audit

The separate workflow 49726626932 produced artifact [16965692602](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49726626932):

- Population: **846,685 documents**.
- Exact NFKC/whitespace deduplication removed **10,463** rows.
- Sample: **600 rows**, 12 strata, 50 per stratum.
- Annotation fields: `audited_category`, `audited_source_relevance`, `audited_language`, `audited_quality`, `audit_notes`.
- In the downloaded artifact, all 600 rows had the four structured annotation fields empty; audit notes were empty.
- Status: `sample_manifest_only_pending_human_review`.

The 600-row sample is from the existing acquired mixture, not the new 42,000-row candidate pilot. The 150-row pilot sample must not be added to it as though it were a single statistical sample.

## 3. Current training-data readiness

| Gate | Current evidence | State |
|---|---|---|
| Pinned source revisions | Five candidate shards validated | partial |
| Raw artifact checksums | Sidecars match pilot summary | pass for five shards |
| Exact dedup within pilot | 42,000 → 41,837 independently reproduced | pass |
| Dedup against 846,685 prior population | Not performed | open |
| Near-duplicate screening across combined corpus | Not performed | open |
| SentencePiece token count for new shards | Not generated | open |
| Human quality/relevance labels | 0 labels in both samples | open |
| Source rights review | All five pilot source statuses pending | open |
| Six-source coverage | CC-zh missing/cancelled | open |
| Production corpus release | No candidate shard approved | blocked |

Do not infer project-token counts from bytes, characters, document counts, or external tokenizer estimates. Count only with the project's pinned SentencePiece model after the combined source inventory is frozen.

## 4. Next execution sequence

1. Re-run or repair only the missing CC-zh shard, then assemble and validate a complete six-source artifact.
2. Build a combined immutable input manifest for the 846,685-document prior population plus the five new shards; preserve source IDs, config, revision, and license metadata at row level.
3. Run one global exact-dedup pass across the combined population. Report within-source and cross-source duplicate attribution separately.
4. Run the existing SimHash/LSH near-duplicate stage on the combined corpus, with threshold and candidate recall limitations recorded.
5. Encode the surviving candidate corpus with the pinned project SentencePiece tokenizer and emit per-source/category/split token counts.
6. Obtain annotations for both audit samples separately; only then produce weighted quality/relevance feedback for the dynamic-mixture scheduler.
7. Keep all source rights statuses pending until reviewed; do not promote these candidate shards into a frozen training release based on metadata labels alone.

## 5. CI and repository state

Foundation validation and parameter-matched copy lookup controls both succeeded on commit `6ed3a5ce5225ec00428c18cf31630715e8402eab`. The Foundation run includes the new validation-feedback-to-mixture-schedule integration test.

PR #30 remains open and draft. No merge was performed.
