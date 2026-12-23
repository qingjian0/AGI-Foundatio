# AGI Corpus Source Review Worklist v1

**Date:** 2026-12-17  
**Branch:** `research/agi-10m-1000-architecture-v2`  
**Registry:** `corpus/source-registry-v1.json`  
**Mixture:** `corpus/mixture-v1.json`  
**Approval manifest:** `corpus/approvals-v1.json`

## 0. Pinned upstream schema supplement

The current active-source review has a pinned revision/schema supplement at:
`docs/data/AGI-100M-UPSTREAM-SCHEMA-REVIEW-2026-12-23.md`.

It records the upstream dataset-card statements, available Viewer fields and sample caveats, exact license-filter behavior, and unresolved source-provenance questions. It does not approve any source or replace reviewer decisions.

## 1. Current gate state

The source registry contains **18 entries**, not 14. Exactly **14 sources are allocated by the current 2,000,000,000-byte mixture**; four additional entries are reserve/quarantine records and are not part of the active mixture.

The approval manifest currently contains **zero approvals**. Therefore:
- active allocated sources awaiting review: 14;
- reserve/quarantine sources outside the active mixture: 4;
- approved active sources: 0;
- corpus staging/assembly: blocked;
- assembled corpus bytes: 0;
- formal matched-budget training runs: 0.

A public dataset page, pinned revision, or dataset-level license label is not itself a source approval. No approval record is fabricated by this worklist.

## 2. Active source review queue

| Source ID | Dataset / config | Mixture allocation | Registry license posture | Required review |
|---|---|---:|---|---|
| `fineweb2_mandarin` | HuggingFaceFW/fineweb-2 · `cmn_Hani` | 550 MB | ODC-BY dataset-level; upstream review required | Confirm dataset terms, attribution requirements, upstream source provenance, and intended model-training use |
| `fineweb2_cantonese` | HuggingFaceFW/fineweb-2 · `yue_Hani` | 150 MB | ODC-BY dataset-level; upstream review required | Same review; preserve Cantonese identity and language metadata |
| `fineweb_en` | HuggingFaceFW/fineweb · `default` | 150 MB | ODC-BY dataset-level; upstream review required | Confirm terms, attribution, provenance, and training use |
| `fineweb2_multilingual_other` | HuggingFaceFW/fineweb-2 · multilingual selector | 40 MB | ODC-BY dataset-level; upstream review required | Verify resolved config list and exclusion of Mandarin/Cantonese/English; confirm terms and provenance |
| `fineweb_edu_en` | HuggingFaceFW/fineweb-edu · `default` | 250 MB | ODC-BY dataset-level; upstream review required | Confirm score metadata, terms, attribution, and underlying webpage provenance |
| `commonpile_stackv2_open_code` | common-pile/stackv2 · `default` | 300 MB | Per-document license required | Verify each record's license against explicit allowlist; retain repository, revision, URL and license metadata |
| `commonpile_arxiv_math_cc` | common-pile/arxiv_papers · `default` | 160 MB | Per-document license required | Verify CC0/CC-BY-4.0 per record and math_logic domain label |
| `commonpile_libretexts_math` | common-pile/libretexts_filtered · `default` | 40 MB | Per-document license required | Verify accepted per-record license, book URL/title, and math_logic label |
| `commonpile_pubmed_scitech` | common-pile/pubmed · `default` | 120 MB | Per-document license required | Verify CC0/CC-BY-4.0 per record, source metadata, and science_technology label |
| `commonpile_arxiv_abstracts_scitech` | common-pile/arxiv_abstracts · `default` | 40 MB | CC0 abstract metadata only | Confirm only abstract text/metadata is exported; do not include full-text attachments; verify science_technology label |
| `commonpile_usgpo_scitech` | common-pile/usgpo · `default` | 40 MB | Mixed public-sector provenance; record review required | Verify item-level public-domain-US provenance and science_technology label |
| `commonpile_news_cc` | common-pile/news · `default` | 100 MB | Per-document license required | Verify each record's license and source URL; reject unknown or unsupported rights |
| `commonpile_library_of_congress_books` | common-pile/library_of_congress · `default` | 40 MB | CC-BY-4.0 dataset label; per-record review required | Verify record-level rights and attribution; dataset tag alone is insufficient |
| `commonpile_project_gutenberg_books` | common-pile/project_gutenberg · `default` | 20 MB | Per-record public-domain status required | Verify public-domain status by jurisdiction and item; retain source/edition metadata |

**Allocation units:** MB above means decimal MB (1,000,000 bytes). The machine-readable mixture is authoritative for exact byte quotas.

## 3. Reserve and quarantine entries

These four registry entries are not allocated in the current mixture and must remain excluded unless the mixture and approval workflow are deliberately revised:

| Source ID | Dataset | Current posture | Disposition |
|---|---|---|---|
| `fineweb2_multilingual_wikipedia_reserve` | wikimedia/wikipedia | CC-BY-SA-3.0 / GFDL; share-alike and attribution review required | Reserve only; no current quota |
| `gair_mathpile_commercial_reserve` | GAIR/MathPile_Commercial | CC-BY-SA-4.0; share-alike review required | Reserve only; no current quota |
| `openwebmath_quarantine` | open-web-math/open-web-math | License metadata unknown | Quarantined; do not ingest |
| `codeparrot_github_code_clean_quarantine` | codeparrot/github-code-clean | Dataset tag does not replace upstream code license | Quarantined; do not ingest |

## 4. Approval record contract

For each active source, a human reviewer must verify the pinned upstream dataset card/terms and the source-specific record policy, then add one approval object to `corpus/approvals-v1.json` containing:

- `source_id`: exact ID from the active registry;
- `approval_id`: stable review ticket/reference;
- `reviewer`: actual reviewer identity;
- `reviewed_at`: ISO-8601 timestamp;
- `license_basis`: exact source terms and relevant record-level policy;
- `permitted_use`: explicit permission basis for the planned machine-learning training use;
- `decision`: `approved` only when the review supports ingestion.

If any source cannot be cleared, leave it unapproved and revise the mixture to replace or remove its allocation before acquisition. Do not silently waive the approval gate.

## 5. Executable gates already present

- `scripts/validate_corpus_plan.py`: validates source IDs, pinned revisions, mixture allocations, byte totals, and approval manifest; `--strict-approved` enforces approval completeness.
- `scripts/audit_corpus_staging.py`: validates staged JSONL metadata, record-level license allowlists, domain labels, source identity, and quota coverage.
- `scripts/prepare_corpus.py`: refuses assembly unless the source plan passes strict approval; streams, normalizes, exact-deduplicates, quota-limits, and writes the manifest.

Recommended gate sequence:

```bash
python scripts/validate_corpus_plan.py
python scripts/validate_corpus_plan.py --strict-approved
python scripts/audit_corpus_staging.py --help
python scripts/prepare_corpus.py --help
```

The first command can validate the plan while reporting pending approvals. The strict approval gate must pass before staging is considered eligible for assembly. The staging audit and assembly commands require actual source files; this worklist does not claim those files exist.

## 6. Immediate next action

Complete the 14 active source reviews and populate the approval manifest with real review records. Then acquire only approved pinned sources, run the staging audit, repair/reject failing records, and assemble the exact-byte corpus. Only after the corpus manifest and hash are produced should the 7-candidate × 3-seed matched pilot be launched.

## 7. Evidence boundary

This document is a review queue, not a legal opinion or an approval. It records the source registry's declared metadata and the repository's gate design. No source was approved, downloaded, staged, assembled, or used for model training by this commit.
