# AGI-100M corpus human-audit operations v1

Date: 2026-12-19  
Branch: `research/agi-100m-from-scratch-v1`  
Status: operating protocol; does not approve any source or release.

## 1. Evidence snapshot

The latest integrated-mixture audit artifact is attached to GitHub Actions run [50437460128](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50437460128), artifact `17289435489`.

- Population after the artifact's NFKC + collapsed-whitespace deduplication: 846,685 documents.
- Sample: 600 documents, selected deterministically with seed `20261212`.
- Allocation: 12 category × source × config strata, 50 rows per stratum.
- Duplicate documents removed during audit preparation: 10,463; cross-category duplicates removed: 0.
- The report status is `sample_manifest_only_pending_human_review`.
- All five annotation columns are present but unfilled: `audited_category`, `audited_source_relevance`, `audited_language`, `audited_quality`, `audit_notes`.
- The five source IDs represented in the integrated sample have license-review status `pending`. This is not the complete 14-source approval ledger.

The separate Chinese/science pilot on run [50437460114](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50437460114) completed acquisition and assembly for six candidate source/config shards. Its human sample and source license reviews remain separate work items; successful acquisition is not approval.

## 2. Row-level annotation protocol

Annotators must inspect the full available document text and the attached source/config metadata. Do not infer correctness, provenance, or license permissions from fluent prose alone.

### 2.1 `audited_category`

Choose one primary content category:

- `zh-general`
- `en-general`
- `code`
- `math-logic`
- `science-tech`
- `books-encyclopedia`
- `education-tutorials`
- `other-languages`
- `other`
- `uncertain`

Classify by the document's dominant content, not by the language in which it is written. An English scientific paper remains `science-tech`, not `en-general`.

### 2.2 `audited_source_relevance`

Choose one:

- `relevant`: document matches the registered dataset/config and intended source description.
- `partially_relevant`: mixed or weakly aligned content, with a useful portion in scope.
- `irrelevant`: unrelated, corrupted, boilerplate-only, or clearly mismatched content.
- `uncertain`: available text/metadata is insufficient to decide.

Record a short reason in `audit_notes` for every `partially_relevant`, `irrelevant`, or `uncertain` decision.

### 2.3 `audited_language`

Choose the dominant language tag used by the project, preserving distinctions between Chinese, English, mixed-language, and other languages. Use `mixed` when substantial content is genuinely multilingual; do not use it merely because proper nouns or code identifiers are foreign.

### 2.4 `audited_quality`

Use an ordinal 1–5 scale:

- `5`: coherent, information-dense, well-structured, and useful for the declared category.
- `4`: good quality with minor noise or formatting issues.
- `3`: usable but noticeably noisy, repetitive, shallow, or incomplete.
- `2`: mostly low-value, malformed, boilerplate-heavy, or weakly relevant.
- `1`: unusable, corrupted, spam-like, nonsensical, or effectively empty.

Quality is about training usefulness and text integrity. It is not a factuality, safety, copyright, or license verdict.

### 2.5 `audit_notes`

Use concise, evidence-based notes. Record the visible reason for category mismatch, language ambiguity, quality defects, duplicated boilerplate, truncation, or suspicious metadata. Do not copy large passages from the source document.

## 3. Review workflow and quality control

1. Preserve the original JSONL and its SHA-256. Annotate a separate copy; never overwrite the acquisition artifact.
2. Complete all 600 rows. Empty fields are unresolved, not implicit approvals.
3. Double-annotate a fixed 10% subset (60 rows), stratified across all 12 strata. Keep annotator identities and independent first-pass labels.
4. Resolve disagreements through a recorded adjudication pass. Never silently replace the first labels.
5. Report raw agreement and category/language agreement separately; for ordinal quality, report exact agreement and weighted agreement.
6. Calculate population-weighted estimates using each row's stratum expansion weight. Also report unweighted sample counts so the weighting is auditable.
7. Publish per-stratum counts, unresolved rows, disagreement counts, and confidence intervals. Do not report only a pooled score.
8. Keep the 180-row Chinese/science pilot review separate from the 600-row integrated-mixture review. Do not combine their denominators.

The 10% overlap is a quality-control allocation, not a replacement for annotating the remaining rows.

## 4. Source-level provenance and license review are separate gates

A positive row-level quality label does not approve a dataset source. For each active source, record:

- exact dataset ID and configuration;
- pinned revision/content hash;
- upstream dataset card and license URL;
- license identifier and any additional terms;
- attribution requirements;
- permitted-use determination for model training and redistribution;
- upstream component/subset provenance where applicable;
- reviewer, review timestamp, decision, and approval ID.

Allowed source-review states should remain explicit: `pending`, `approved`, or `rejected`. A source with missing or ambiguous terms remains pending until reviewed. Do not convert a dataset-card claim into an independently verified legal conclusion.

## 5. Reporting and release calculations

The audit report must include:

- sample artifact ID and SHA-256;
- population and sample sizes;
- sampling seed, stratum definitions, and expansion weights;
- number of completed, missing, and adjudicated annotations;
- weighted and unweighted category, language, relevance, and quality distributions;
- per-stratum results and uncertainty intervals;
- source-level review status, kept separate from row labels.

The current release target uses the `identity_utf8_byte_v1` tokenizer. Count only the globally deduplicated, eligible, approved text with that exact tokenizer. Raw archive bytes, JSONL framing bytes, and historical SentencePiece token counts are not corpus coverage.

## 6. Release gate remains unchanged

This protocol does not relax or replace existing gates. The current state remains:

- source approvals: 0/14;
- formal released corpus: 0;
- formal AGI-100M pretraining runs: 0.

Release proceeds only after the existing human-review, source-provenance/license, approved-source rebuild, global deduplication, exact byte-token recount, quota, manifest, and release-hash checks all pass.

## 7. Immediate execution order

1. Export the 600-row integrated sample with the five annotation fields and source metadata intact.
2. Assign the 12 strata across annotators and reserve the 60-row overlap subset.
3. Finish the six-source Chinese/science sample as a separate annotation batch.
4. Complete source-by-source provenance review for all 14 active allocations.
5. Run the adjudication and weighted reporting pipeline.
6. Only then rebuild and recount an approved-only corpus release.
