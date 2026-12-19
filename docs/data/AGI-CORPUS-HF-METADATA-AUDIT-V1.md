# AGI Corpus Hugging Face Metadata Audit v1

**Audit date:** 2026-12-17  
**Target branch:** `research/agi-10m-1000-architecture-v2`  
**Scope:** Live Hugging Face Hub repository metadata for all 16 dataset IDs in the source registry.  
**Method:** Batch repository metadata lookup for pinned revision SHA, visibility, gated status, license tag, last-modified date and dataset-card description.

## 1. Executive result

All 16 registered dataset IDs resolve on the Hub. All 16 live repository SHAs match the revisions pinned in `corpus/source-registry-v1.json`.

This confirms repository identity and revision pinning at the time of audit. It does **not** approve any source, establish rights for every underlying record, or prove that the configured split/config is downloadable or that the export schema matches the staging contract.

Live status:
- 15 repositories report public and not gated.
- `GAIR/MathPile_Commercial` reports public visibility with `gated=auto`; it remains reserve-only and is not in the mixture.
- Active allocated sources: 14.
- Active source approvals: 0.
- Corpus bytes assembled: 0.

## 2. Pinned revision verification

| Dataset ID | Pinned SHA matches Hub | Hub license tag | Hub gated |
|---|---|---|---|
| `HuggingFaceFW/fineweb-2` | Yes | `odc-by` | No |
| `HuggingFaceFW/fineweb` | Yes | `odc-by` | No |
| `HuggingFaceFW/fineweb-edu` | Yes | `odc-by` | No |
| `common-pile/stackv2` | Yes | Not returned | No |
| `common-pile/arxiv_papers` | Yes | Not returned | No |
| `common-pile/libretexts_filtered` | Yes | Not returned | No |
| `common-pile/pubmed` | Yes | Not returned | No |
| `common-pile/arxiv_abstracts` | Yes | Not returned | No |
| `common-pile/usgpo` | Yes | Not returned | No |
| `common-pile/news` | Yes | Not returned | No |
| `common-pile/library_of_congress` | Yes | `cc-by-4.0` | No |
| `common-pile/project_gutenberg` | Yes | Not returned | No |
| `wikimedia/wikipedia` | Yes | `cc-by-sa-3.0, gfdl` | No |
| `GAIR/MathPile_Commercial` | Yes | `cc-by-sa-4.0` | Yes (`auto`) |
| `open-web-math/open-web-math` | Yes | Not returned | No |
| `codeparrot/github-code-clean` | Yes | `apache-2.0` | No |

"Not returned" means the Hub metadata response did not expose a top-level license field; it is not a claim that the dataset has no license. The pinned source registry's per-record policies remain authoritative for staging filters until the upstream card and source records are reviewed.

## 3. High-value card findings

### FineWeb2 / FineWeb / FineWeb-Edu

The live cards identify ODC-BY for the datasets. FineWeb2 describes itself as a multilingual web corpus, FineWeb as English web data, and FineWeb-Edu as an educationally filtered English web subset. Keep URL and language metadata. FineWeb-Edu's score field remains required by the source registry.

The FineWeb2 dataset supports many language configurations. The registry's `multilingual_non_zh_en` entry is an exporter-side selector, not a literal Hub config name. The exporter must resolve it against the pinned dataset's actual config list and persist the resolved config list in its export manifest.

### Common Pile

- Stack V2's card says it filters to openly licensed repositories and provides per-document license metadata. Keep the explicit allowlist in the source registry and reject any license not listed.
- ArXiv Papers includes CC-BY, CC-BY-SA and CC0 source papers. The current allowlist intentionally excludes CC-BY-SA; the exporter must filter per record.
- LibreTexts includes public-domain, CC-BY, CC-BY-SA and GFDL sections. The current automatic allowlist excludes share-alike/GFDL records.
- PubMed's card describes papers with CC-BY, CC-BY-SA and CC0 licensing. The current allowlist excludes CC-BY-SA and must be applied per record.
- ArXiv Abstracts states that abstract metadata is CC0 regardless of the paper's full-text license. Export abstracts only; do not infer rights for full-text attachments.
- News sources include CC-BY and CC-BY-SA. The current allowlist accepts CC-BY-4.0 only; verify record metadata.
- Library of Congress has a dataset-level CC-BY-4.0 tag, while its card describes a public-domain book subset. Keep per-record review and attribution/source fields rather than relying on the tag alone.
- Project Gutenberg's card says the included English books are marked public domain in supplied metadata. Preserve record-level work identifiers and jurisdictional review.

### Reserve and quarantine

- Wikimedia Wikipedia is tagged CC-BY-SA-3.0/GFDL; keep it outside the active mixture pending share-alike and attribution design.
- MathPile Commercial is tagged CC-BY-SA-4.0 and gated automatically; keep reserve-only.
- OpenWebMath's Hub metadata response did not return a top-level license; keep quarantined.
- CodeParrot GitHub Code Clean carries a repository-level Apache-2.0 tag, but that tag does not independently relicense all upstream GitHub code; keep quarantined.

## 4. Required exporter and staging corrections

1. Resolve FineWeb2's `multilingual_non_zh_en` selector to concrete configs from the pinned revision; persist the resolved config IDs and exclusions.
2. For all Common Pile sources, preserve original source URL, source ID, document ID and metadata. Apply per-record license allowlists before writing staging shards.
3. For ArXiv abstracts, ensure the exporter reads only the abstract field and never substitutes paper body/full text.
4. For FineWeb-Edu, retain the score field and verify it reaches the staging JSONL top-level `score` or accepted metadata path.
5. For USGPO, require the explicit `public-domain-us` record marker and reject third-party content.
6. Keep all reserve/quarantine records out of the active export job.

## 5. Evidence boundary and next gate

This audit establishes live Hub metadata and pinned revision consistency only. It does not download or inspect document-level records, does not issue a legal approval, and does not change `corpus/approvals-v1.json`.

Next technical gate:
- resolve and persist actual FineWeb2 config IDs;
- run small sample exports for each active source;
- compare each emitted JSONL record against the source registry's required fields and per-record license policy;
- run `scripts/audit_corpus_staging.py` against the sample inbox;
- produce a source-level sample QA report;
- keep formal corpus assembly and training blocked until all active sources have genuine approval records and quota coverage.

No corpus acquisition, approval, assembly or model training is claimed by this metadata audit.
