# AGI-100M arXiv Metadata Enrichment Design V1

Date: 2026-12-18  
Status: implementation added with fixture tests; no live bulk metadata harvest performed.

## Authoritative metadata source

The arXiv Atom API returns Atom XML entries containing an arXiv `<category>` list and an `<arxiv:primary_category>` element. The primary category is the official primary classification; secondary categories are retained separately. The metadata API is keyed by arXiv IDs and is suitable for enriching Common Pile records whose IDs or URLs preserve those identifiers.

For large metadata harvests, arXiv identifies OAI-PMH as its preferred bulk metadata mechanism. The query API is appropriate for bounded ID lookups and incremental repair. The API terms specify no more than one request every three seconds and a single connection at a time; the client follows this serial policy.

## Implementation

- `scripts/enrich_arxiv_categories.py` normalizes modern and legacy IDs, parses Atom XML, retains primary and secondary categories, and enriches JSONL without changing source text.
- A local JSON cache avoids repeat lookups; cache writes are atomic.
- Requests are serial, batches contain at most 50 IDs, and transient HTTP/network errors use bounded exponential backoff.
- Each enriched record carries provider, exact metadata URL, retrieval timestamp, and mapping version.
- A sidecar manifest records input/output counts, missing IDs, not-found IDs, unique IDs, request policy, and mapping version.
- `tests/test_enrich_arxiv_categories.py` covers ID parsing, category parsing, missing primary category, and cache behavior.

## Labeling integration

The output adds `arxiv_metadata.primary_category` and `arxiv_metadata.categories`, then applies the shared explicit-taxonomy classifier to emit `domain_label`, method, confidence, evidence, and a separate `domain_label_provenance` record. The HF exporter also accepts nested arXiv enrichment metadata, so either pre-export enriched records or post-export staging rows retain the same label semantics. This integration is covered by fixture tests; no live API harvest has been run.

## Operational boundary

This commit does not approve any source, download Common Pile records, perform a bulk harvest, assemble the corpus, or train a model. It establishes the deterministic enrichment component and local fixture tests. Live API access should be run only after source approval and with the documented rate policy.

## References

- arXiv API User's Manual: https://github.com/arXiv/arxiv-docs/blob/develop/source/help/api/user-manual.md
- arXiv Bulk Data Access: https://github.com/arXiv/arxiv-docs/blob/develop/source/help/bulk_data.md
- arXiv API Terms of Use: https://info.arxiv.org/help/api/tou.html
