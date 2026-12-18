# AGI-100M LibreTexts and USGPO Domain Mapping Protocol V1

Date: 2026-12-18
Status: review protocol; no source mappings approved and no corpus records processed.

## Purpose

Define a reproducible, auditable route for assigning the required `math_logic` and `science_technology` labels to LibreTexts and USGPO records. This protocol deliberately separates candidate discovery from accepted labels. A title, URL path, collection name, or body-text keyword may identify a record for human review, but is not sufficient evidence for an automatic domain label.

## Current source-schema facts

### LibreTexts

The inspected Common Pile schema exposes `id`, `text`, `source`, and metadata including `author`, `book_url`, `license`, `provenance`, `title`, and `url`. It does not expose an explicit subject taxonomy field in the inspected schema.

Use `id`, canonical `book_url`, and upstream book/section identifiers as stable lookup keys. Preserve title and URL as descriptive evidence only. Do not infer a math label from a title containing words such as algebra, calculus, or statistics.

### USGPO

The inspected Common Pile schema exposes `collection`, `id`, `title`, `author`, `text`, `source`, and metadata including `license` and `url`. It does not expose a science/technology taxonomy field in the inspected schema. Government collections are heterogeneous; collection membership alone must not imply a science/technology label.

Use the GovInfo package/document identifier and collection as lookup keys. Preserve title, author, and URL as descriptive evidence only.

## Required mapping record

Each accepted mapping must be stored as a versioned JSONL record with these fields:

- `source_id`: `commonpile_libretexts_math` or the relevant USGPO source identifier.
- `record_id`: exact upstream record identifier.
- `canonical_url`: stable upstream record or book/document URL.
- `domain_label`: exactly `math_logic` or `science_technology`.
- `taxonomy_authority`: URL or identifier of the upstream official taxonomy/catalog record.
- `taxonomy_value`: exact upstream subject/category value; never a locally invented category.
- `mapping_method`: `human_reviewed_authoritative_mapping_v1`.
- `reviewer_id`: accountable reviewer identifier.
- `reviewed_at`: UTC timestamp.
- `mapping_version`: immutable mapping release identifier.
- `evidence_note`: concise explanation connecting the authority taxonomy entry to the record.
- `decision`: `accept`, `reject`, or `defer`.

Rejected and deferred records remain in the audit log but must not be exported as labeled training records.

## Review workflow

1. Pin the source dataset revision and capture the exact upstream record identifiers.
2. Build candidate queues from stable identifiers and descriptive metadata. Candidate retrieval is not classification.
3. Resolve each candidate against an authoritative upstream catalog, subject hierarchy, course taxonomy, or document classification record.
4. Have a reviewer assign accept/reject/defer and record the exact taxonomy value and authority reference.
5. For ambiguous or multi-domain records, defer rather than force a single label. Multi-label handling requires a separately versioned policy.
6. Export only accepted mappings. Attach the mapping version and complete provenance to every staged record.
7. Run the staging audit and independently sample the exported records before any corpus assembly.

## Evaluation gates

Evaluate on a stratified, human-adjudicated holdout that is separate from the mapping-construction sample. Report at minimum:

- mapping coverage: accepted labeled records / eligible source records;
- precision per domain label;
- recall per domain label on the adjudicated sample;
- confusion matrix, including unlabeled/deferred cases;
- reviewer agreement and adjudication rate;
- license-eligible coverage separately from taxonomy coverage.

Do not report accuracy from only accepted records; that would hide false negatives and deferred records. Do not combine LibreTexts and USGPO metrics into one score.

The minimum sample size and release thresholds must be declared before evaluation and recorded in the mapping release manifest. Until those thresholds are approved and measured, the mapping is experimental and cannot unlock source staging.

## Integration contract

- The shared classifier may consume only the accepted mapping fields as explicit taxonomy evidence.
- Preserve `domain_label_method`, `domain_label_confidence`, and `domain_label_evidence` on each record.
- Use a distinct method value for human-reviewed mappings; do not label these as `explicit_taxonomy_metadata_v1`.
- The staging and assembly gates must reject missing mapping version, authority reference, reviewer, timestamp, or evidence.
- License allowlists and source approvals remain independent gates. A taxonomy mapping does not approve a license or source.
- No raw corpus text or personal reviewer information beyond a stable reviewer identifier belongs in Git.

## Current status

- LibreTexts authoritative taxonomy mapping: 0 approved.
- USGPO authoritative taxonomy mapping: 0 approved.
- Human-reviewed evaluation sample: not yet assembled.
- Source approvals: unchanged at 0/14.
- Real staging, corpus assembly, and formal matched-budget training: not started.

## Related implementation

- `scripts/domain_labels.py`
- `scripts/audit_corpus_staging.py`
- `scripts/prepare_corpus.py`
- `docs/data/AGI-DOMAIN-TAXONOMY-SOURCE-SCHEMA-AUDIT-V1.md`


## Implemented mapping-registry integration

The exporter accepts an optional JSONL mapping registry through
`--mapping-registry`. Only rows with `decision: "accept"` and the complete
authoritative mapping fields are eligible. Lookup requires an exact
`(source_id, record_id)` match and an exact `canonical_url` match; the
mapped label must also match the source's required domain. Rejected and
deferred rows remain non-exportable.

Exported records preserve a `domain_label_provenance` object containing the
mapping version, taxonomy authority/value, reviewer identifier, review time,
canonical URL, record ID, and evidence note. The staging audit independently
checks these fields and rejects incomplete or mismatched provenance.

This integration does not create mappings or approve any source. The current
approved mapping count remains zero until human-reviewed records are added.
