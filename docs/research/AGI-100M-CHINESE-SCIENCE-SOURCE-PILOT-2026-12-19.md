# AGI-100M Chinese/science source-candidate pilot — 2026-12-19

## Executive status

The source-candidate pilot completed successfully in GitHub Actions run
`50450289518`. All seven jobs passed: six source collection jobs and one assembly job.

Artifact: `17295581616` (`agi-100m-chinese-source-candidate-pilot-v1`), with per-source raw shard artifacts also retained.

The pilot is a reproducible candidate sample, not an approved training corpus.

## 1. Collection inventory

| Shard | Dataset | Records | UTF-8 bytes | Declared license | License review |
|---|---|---:|---:|---|---|
| fineweb2-cmn | HuggingFaceFW/fineweb-2, cmn_Hani | 10,000 | 52,852,540 | ODC-BY | pending |
| cc-zh | TiWu-Lab/CC-zh | 2,000 | 7,164,603 | ODC-BY | pending |
| ultrafineweb-zh | openbmb/Ultra-FineWeb, zh | 10,000 | 47,620,432 | Apache-2.0 | pending |
| fineweb2-hq-cmn | epfml/FineWeb2-HQ, cmn_Hani | 10,000 | 51,588,513 | ODC-BY | pending |
| chineseweb2-highquality | Morton-Li/ChineseWebText2.0-HighQuality | 10,000 | 36,264,161 | Apache-2.0 | pending |
| scientific-papers-3 | scientifi-papers/scientific-papers, papers-3 | 2,000 | 37,178,134 | CC-BY-4.0 | pending |
| **Total** | **6 source shards** | **44,000** | **232,668,383** | — | — |

The source revisions and SHA-256 values are pinned in the artifact metadata and candidate-pilot summary.

## 2. Deduplication and sample audit

The candidate-pilot summary reports:
- raw documents: 44,000;
- deduplicated population: 43,837;
- duplicate documents removed: 163;
- cross-category duplicates removed: 0;
- human-audit sample: 180 documents;
- six strata, 30 documents per category × source × config stratum;
- audit report status: valid;
- source content hashes verified against sampled text for all 180 rows.

All five human annotation fields remain blank:
- `audited_category`;
- `audited_source_relevance`;
- `audited_language`;
- `audited_quality`;
- `audit_notes`.

The audit report explicitly records that sampling does not verify source licenses or underlying content rights. No candidate records are approved for formal pretraining by this report.

## 3. Evidence boundary

This pilot establishes that the six pinned source shards were fetched, filtered, validated, assembled, deduplicated, and sampled reproducibly. It does not establish:
- full-dataset coverage or 2B-token coverage;
- that every underlying work is covered by the declared dataset license;
- human content quality or category accuracy;
- formal training permission;
- byte-token counts for the complete 2B corpus.

Keep content-quality review separate from source-rights review. Do not convert pending licenses or blank human labels into approved status.

## 4. Separate full-corpus human-audit workflow remains blocked

The dedicated acquired-mixture audit workflow remains a distinct workflow from this successful six-source pilot.

Latest observed audit workflow run:
- run `50450285327`;
- head `5364df74d8b475e1752eff674864ec05b57ff791`;
- conclusion: failure;
- jobs: zero;
- artifacts: zero.

The GitHub Actions API exposes no job log for this run. The workflow file is active and its source artifact default points to acquisition run `49860814531`; that acquisition run is completed successfully and its expected artifact `agi-100m-mixture-expansion-v1` exists with digest
`sha256:c731557993b77aec911f75f720dcadfc5a7e905372a8828a5dc478561dfaa89f`.

Therefore the source acquisition artifact itself is present. The zero-job failure is not yet explained by a failed sampling or export step, because no job was created. Keep the workflow-loading/dispatch diagnosis open until GitHub exposes an actionable check or validation message.

Relevant runs:
- [Chinese/science source-candidate pilot 50450289518](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50450289518)
- [Acquired-mixture audit workflow 50450285327](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50450285327)
- [Source acquisition run 49860814531](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49860814531)

**Current decision:** retain all six shards as pinned candidate sources; keep all six source approvals pending; use the 180-row sample for an initial human review round; do not promote any row to the formal pretraining mixture yet.
