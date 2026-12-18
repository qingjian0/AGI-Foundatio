# AGI-100M acquired-mixture human annotation protocol

Date: 2026-12-17
Applies to audit artifact: `agi-100m-acquired-mixture-human-audit-v1`
Source acquisition: run `49860814531`, artifact `17030259275`
Audit sample: run `49963422562`, artifact `17074293204`

## 1. Current state

The frozen audit artifact contains 600 sampled documents from 846,685 deduplicated documents, across 12 category × source × config strata. Each stratum has at most 50 sampled records; the artifact records its population, sample count, and expansion weight. The five represented source families have `license_review_status=pending`.

The artifact is a reproducible annotation queue, not a completed audit. All four human annotation fields are blank in the delivered sample. Do not report human-label accuracy, corpus quality pass rates, or source-rights approval from this artifact.

## 2. Annotation fields and allowed values

Annotators must preserve every original field and fill only the four audit fields plus notes.

| Field | Allowed values | Decision rule |
|---|---|---|
| `audited_category` | `zh-general`, `en-general`, `math-logic`, `code`, `science-tech`, `books-encyclopedia`, `education-tutorials`, `other-languages`, `out-of-scope`, `uncertain` | Label the document's dominant training-use domain, not merely a keyword appearing in it. |
| `audited_source_relevance` | `relevant`, `partially-relevant`, `irrelevant`, `uncertain` | Judge whether the content matches the declared source/config and claimed category. This is content relevance only, not a license judgment. |
| `audited_language` | `zh`, `en`, `mixed`, `other`, `non-linguistic`, `uncertain` | Use the language of substantive content. Code/math notation alone is not English. |
| `audited_quality` | `high`, `medium`, `low`, `invalid`, `uncertain` | Judge usefulness, coherence, completeness, duplication/artifact contamination, and obvious corruption. Do not infer factual truth from fluency alone. |
| `audit_notes` | free text | Record short evidence for borderline, low-quality, irrelevant, or uncertain decisions. |

### Category decision rules

- `zh-general`: substantive Chinese prose or dialogue not better classified as a specialist domain.
- `en-general`: substantive English prose not better classified as a specialist domain.
- `math-logic`: mathematical problem, derivation, proof, formal logic, or worked solution is the dominant content.
- `code`: source code, programming examples, code documentation, or code-centric discussion is dominant.
- `science-tech`: scientific/technical research, methods, results, engineering explanation, or technical paper content is dominant.
- `books-encyclopedia`: reference/encyclopedic or book-like material whose primary value is broad factual coverage rather than specialist research.
- `education-tutorials`: instructional lesson, course material, textbook exercise, or stepwise teaching content.
- `other-languages`: substantive content in a language outside Chinese and English, unless another category is clearly dominant.
- `out-of-scope`: empty, corrupted, spam, metadata-only, or unrelated material.
- `uncertain`: insufficient evidence to make a reliable decision.

Choose the most specific dominant category. A document can be English-language and still belong to `science-tech`, `math-logic`, or `code`; language and category are separate labels.

### Quality rubric

- `high`: coherent, substantive, sufficiently complete, readable, and useful for the assigned category.
- `medium`: mostly useful but with notable noise, missing context, formatting issues, shallow content, or partial incompleteness.
- `low`: weak relevance, repetitive filler, severe incompleteness, low information density, or substantial extraction artifacts.
- `invalid`: empty/garbled, boilerplate-only, spam, non-content, or clearly unusable.
- `uncertain`: insufficient context or expertise to judge.

Do not treat popularity, length, a source's reputation, or fluent writing as a substitute for content-level quality.

## 3. Annotation workflow and agreement

1. Keep the original artifact immutable; work on a copy of `human-audit-sample.jsonl`.
2. Assign each record a stable row key using `content_sha256` (fall back to `document_id` only if the hash is absent).

   The current sampler computes `content_sha256` from the exact UTF-8 text bytes for every selected row. It marks the value as `source_verified_against_text` when the upstream digest matches; otherwise it derives the stable hash and preserves any differing upstream value in `source_content_sha256`.
3. Have two annotators independently label at least 20% of the 600 records, selected across all 12 strata. Do not show the first annotator's labels to the second.
4. Adjudicate every disagreement on category, source relevance, language, or quality; retain the two raw labels and adjudicated result in a separate annotation ledger.
5. Record annotator ID, annotation date, rubric version, adjudicator, and adjudication rationale in the ledger. Do not put personal information in the public corpus.
6. Mark uncertain rather than guessing. Report uncertain and unlabelled counts separately; never silently drop them.
7. Hash the final labeled JSONL and publish the rubric version, input artifact digest, annotation-ledger digest, and evaluator version together.

Report raw agreement and Cohen's kappa for the double-labeled subset by field. Because class imbalance can distort kappa, also report per-class agreement and the full disagreement table. Resolve disagreements before computing final weighted estimates.

## 4. Population-weighted estimates

The sampling design is stratified by category × source × config. For stratum (h), use the artifact's expansion weight (w_h=N_h/n_h), where (N_h) is the stratum population and (n_h) is its sample count.

For any binary indicator (y), estimate its population proportion as:

[
\hat p=\frac{\sum_h\sum_{i\in s_h}w_h y_{hi}}{\sum_h N_h}
]

Use the weights in the JSONL; do not replace them with equal weights. Report both the unweighted sample distribution and weighted population estimate. For category/source relevance/quality, publish weighted proportions by category and by source/config. Report effective sample size and a stratified bootstrap confidence interval; resample records within each original stratum and preserve stratum weights. Do not use a naive unstratified bootstrap.

The 600-record sample supports triage and an initial audit estimate, not precise claims about rare defects. If confidence intervals are too wide for a release decision, draw a new, pre-registered supplemental sample from the affected strata and record its separate seed and artifact digest.

## 5. Separate source-rights review

Content annotation cannot approve source rights. Each source/config/revision requires a separate evidence record with:

- exact dataset repository, revision, config, split, and file list;
- dataset card snapshot and exact license text/version;
- applicable terms-of-use URL and archived copy/hash;
- upstream source mapping and any source-level restrictions;
- attribution, share-alike, redistribution, and notice obligations;
- privacy/personal-data review status and exclusion procedure;
- reviewer, review date, decision, evidence links, and unresolved questions.

Keep status `pending` until the source-level review is completed and documented. A dataset card's top-level license field, an API download succeeding, or a declared license in metadata is not sufficient evidence on its own. A `verified` metadata value is an accountable human declaration, not an automatic tool result.

## 6. Release gates

A candidate corpus can proceed to a frozen training-corpus review only when all of the following are true:

- all sampled records have adjudicated labels or an explicitly documented uncertain disposition;
- weighted quality and relevance estimates meet pre-registered thresholds;
- double-annotation agreement and disagreement adjudication are reported;
- all included source/config/revision entries have completed source-rights review;
- excluded or quarantined sources are physically separated from the training manifest;
- deduplication, benchmark-contamination, privacy, and train/validation/test separation checks are rerun on the exact frozen artifact;
- artifact hashes, tokenizer hash, filtering config, source registry, and final manifest are immutable and reproducible.

The current 600-record audit artifact does not yet meet these gates.

## 7. Current data-priority implication

The linked acquisition snapshot reports 1,207,648,609 tokens against a 2,000,000,000-token target. Its largest arithmetic gaps are Chinese general (560,186,865), English general (251,455,663), and science/technology (150,856,270). Math/logic is 331,128,879 tokens above its category quota, and education/tutorials is 4,882,957 above quota.

Use these figures only to prioritize candidate collection and audit effort. Do not treat a category quota as a quality score, and do not add more over-quota math data until the mixture has been rebalanced and the content audit supports it.

## 8. Reproducibility references

- Acquisition run: `49860814531`
- Acquisition artifact: `17030259275`
- Acquisition artifact SHA-256: `c731557993b77aec911f75f720dcadfc5a7e905372a8828a5dc478561dfaa89f`
- Audit run: `49963422562`
- Audit artifact: `17074293204`
- Audit artifact SHA-256: `7cd9bca4260ae09ce01d540c9ff991b764ab2de8df3c52b11aeede4cbe8d33e0`
- Audit seed: `20261212`
- Sample size: 600
- Population: 846,685 deduplicated documents
- Strata: 12
- Status: `sample_manifest_only_pending_human_review`
