# AGI-100M corpus human-audit operations v1

Date: 2026-12-19  
Branch: `research/agi-100m-from-scratch-v1`  
Status: operating protocol; does not approve any source or release.

## 1. Evidence snapshot

Integrated-mixture audit: [run 50437460128](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50437460128), artifact `17289435489`.

- 846,685 deduplicated documents; 600-row deterministic sample; 12 category × source × config strata, 50 rows each.
- Seed `20261212`; 10,463 duplicates removed; 0 cross-category duplicates.
- Status: `sample_manifest_only_pending_human_review`; all annotation fields remain blank.
- Chinese/science pilot [run 50437460114](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50437460114) is a separate 180-row review population.

## 2. Executable annotation schema

The exact labels below match `scripts/merge_human_audit_annotations.py` and `scripts/evaluate_acquired_mixture_audit.py`. This executable contract takes precedence over conflicting shorthand in older research notes.

### `audited_category`

`zh-general`, `en-general`, `math-logic`, `code`, `science-tech`, `books-encyclopedia`, `education-tutorials`, `other-languages`, `uncertain`.

Classify dominant training-use domain, not merely language. An English scientific paper is `science-tech`; Chinese mathematical proofs are `math-logic`.

### `audited_source_relevance`

`relevant`, `partially_relevant`, `irrelevant`, `uncertain`.

Judge alignment with declared source/config and intended category. This is not a license decision.

### `audited_language`

`zh`, `en`, `mixed`, `other`, `uncertain`.

Judge substantive content language. Code identifiers and math notation do not make a document English.

### `audited_quality`

`high`, `medium`, `low`, `unusable`, `uncertain`.

- `high`: coherent, substantive, sufficiently complete, readable, useful.
- `medium`: mostly useful with notable noise, missing context, or formatting defects.
- `low`: repetitive, shallow, severely incomplete, or materially affected by extraction artifacts.
- `unusable`: empty, garbled, spam-like, boilerplate-only, or non-content.
- `uncertain`: insufficient evidence or expertise.

This is a categorical rubric, not a 1–5 numeric score. Quality is not a factuality or license verdict. Any `uncertain` label requires a non-empty `audit_notes` value.

## 3. Automated review packet

The acquisition audit workflow now exports:

- `reviewer-a-600.csv`: all 600 records.
- `reviewer-b-double-review.csv`: deterministic 20% overlap, stratified across all 12 strata (120 records for the current sample).
- `review-packet-manifest.json`: source sample SHA-256, seed, per-stratum counts, overlap size, and exact merge schema.

Exporter: `scripts/export_acquired_mixture_audit.py`. Both CSVs preserve document ID, full text, source/config/revision, content hash, predicted category, stratum, and sampling weight. Annotation columns begin blank. The second reviewer must work independently without seeing the first reviewer's labels.

Preserve both raw CSVs. Adjudicate disagreements into a separate final CSV; do not overwrite either original annotation packet.

## 4. Merge and evaluate

The adjudicated final CSV must contain these exact columns:

```text
文档ID,人工类别,来源相关性,人工语言,人工质量,审核备注
```

```bash
python scripts/merge_human_audit_annotations.py \
  --sample /path/to/human-audit-sample.jsonl \
  --annotations-csv /path/to/adjudicated-final.csv \
  --output data/human-audit-labeled.jsonl \
  --report data/human-audit-merge-report.json \
  --require-complete

python scripts/evaluate_acquired_mixture_audit.py \
  --input data/human-audit-labeled.jsonl \
  --output data/human-audit-evaluation.json
```

Merge by `document_id`, never row number. The merge tool rejects duplicate/unknown IDs and invalid labels, and preserves original text, provenance, and sampling weights.

## 5. Agreement and weighted reporting

For the 120 double-reviewed rows, report per-field raw agreement, Cohen's kappa, per-class agreement, and disagreement tables. Retain both raw labels and adjudicated results.

For population estimates, use supplied stratum expansion weights. Publish weighted and unweighted distributions, coverage, effective sample size, per-stratum counts, and stratified uncertainty intervals. Keep the 180-row Chinese/science pilot separate from the 600-row integrated audit.

## 6. Source provenance and release gate

Content quality labels do not approve source rights. Each active source/config/revision requires pinned revision, dataset card, license and terms evidence, upstream component provenance, attribution/permitted-use review, reviewer, timestamp, decision, and approval ID.

Current state: source approvals 0/14; formally released corpus 0; formal AGI-100M pretraining runs 0. Release requires completed human review, source-level rights review, approved-source rebuild, global deduplication, exact tokenizer recount, quota checks, contamination/privacy checks, split isolation, immutable manifest, and release hash.

The historical 1,207,648,609 count is SentencePiece tokens. It is not directly comparable to the separate 2B UTF-8 byte-token contract.
