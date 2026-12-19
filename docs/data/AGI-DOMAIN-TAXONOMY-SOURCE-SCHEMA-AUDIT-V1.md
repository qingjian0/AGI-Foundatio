# AGI-100M Domain Taxonomy Source Schema Audit V1

Date: 2026-12-18
Status: metadata schema audit; no corpus download or training performed.

## Scope

The Hugging Face Dataset Viewer schema and two preview rows were inspected for the following pinned Common Pile datasets. This is a schema/sample audit, not a complete statistical audit of all records.

| Dataset | Exposed fields relevant to taxonomy | Finding |
|---|---|---|
| `common-pile/arxiv_papers` | `id`, `text`, `source`, `created`, `added`, `metadata.license/authors/submitter/url` | No arXiv subject/category field in the exposed schema. |
| `common-pile/libretexts_filtered` | `id`, `text`, `source`, `metadata.author/book_url/license/provenance/title/url` | No explicit subject taxonomy field. URL/title can be useful for candidate retrieval but are not sufficient evidence for an automatic label. |
| `common-pile/pubmed` | `id`, `text`, `source`, `metadata.license/url/journal/authors` | No MeSH terms or explicit subject taxonomy in the exposed schema. |
| `common-pile/arxiv_abstracts` | `id`, `text`, `source`, `metadata.license/full_text_license/authors/submitter/url` | No arXiv category field in the exposed schema. Abstract license and full-text license are separate fields and must remain separate. |
| `common-pile/usgpo` | `collection`, `id`, `title`, `author`, `text`, `source`, `metadata.license/url` | No science/technology taxonomy field. The source contains heterogeneous government documents. |

## Engineering conclusion

The metadata-only classifier correctly labels records only when explicit taxonomy evidence exists (for example, an arXiv category field such as `math.NT` supplied by an upstream enrichment step). The inspected Common Pile schemas do not expose that field for arXiv papers or abstracts. The other inspected sources also lack explicit taxonomy fields.

Therefore, the current classifier integration is a safe partial mechanism, not a complete source-specific labeling solution. It will leave records unlabeled when taxonomy evidence is absent; the staging and assembly gates will reject those records for sources with a required domain label.

## Required next work by source

1. **arXiv papers and abstracts:** add a reproducible arXiv metadata enrichment stage keyed by arXiv ID, retaining the official primary category, source URL, retrieval timestamp, and enrichment manifest. Never infer category from the paper text alone.
2. **LibreTexts:** identify a stable upstream subject taxonomy or build a reviewed book/section allowlist. Do not treat URL path strings or title keywords as final labels.
3. **PubMed:** obtain explicit MeSH/subject metadata from an authoritative record source keyed by PMID/PMCID, with mapping version and provenance. Do not classify solely from article prose.
4. **USGPO:** create a curated collection/document taxonomy allowlist with source record identifiers and review provenance. Do not label every government document as science/technology.
5. Add coverage and precision evaluation on a stratified, human-reviewed sample before enabling any automated source at scale.

## Current gates

- No source approval is granted by this audit.
- No real source export, staging, corpus assembly, or model training was performed.
- The existing zero-approval gate remains unchanged.
- A source can be considered taxonomy-ready only when its required label has record-level provenance and the staging audit passes.

## Implementation references

- `scripts/domain_labels.py`: conservative explicit-taxonomy classifier.
- `scripts/export_hf_dataset.py`: carries top-level and nested taxonomy fields into the classifier.
- `scripts/audit_corpus_staging.py`: checks label, method, confidence, and evidence.
- `scripts/prepare_corpus.py`: rechecks taxonomy provenance at assembly time.
