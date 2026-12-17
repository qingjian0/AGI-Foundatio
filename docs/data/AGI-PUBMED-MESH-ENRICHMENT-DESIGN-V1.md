# AGI-100M PubMed MeSH Enrichment Design V1

Date: 2026-12-18  
Status: implementation and fixture tests added; no live bulk retrieval performed.

## Source and fields

NCBI PubMed E-utilities EFetch returns PubMed XML. The `MedlineCitation/MeshHeadingList/MeshHeading` structure contains `DescriptorName` elements (including descriptor UI and major-topic flag) and optional `QualifierName` elements. The parser preserves descriptor and qualifier identifiers, major-topic flags, and the `AutoHM` marker. Automatically mapped headings remain distinguishable from other headings; the raw fields are retained rather than silently treating them as human-curated.

Common Pile PubMed identifiers may be PMCID values. The pipeline resolves PMCID to PMID using the NCBI PMC ID Converter, then retrieves MeSH from PubMed EFetch. PMCID-to-PMID mapping and PubMed record metadata are cached separately.

## Request policy

NCBI recommends no more than 3 E-utilities requests per second without an API key and up to 10 requests per second with a key. The client is serial and defaults to 0.34 seconds between requests without a key, or 0.12 seconds with a key. It uses bounded retries for transient HTTP/network failures, batches up to 200 PMIDs per EFetch request, and sends `tool` and `email` identification parameters. Configure `NCBI_API_KEY` and `NCBI_EMAIL` as environment variables; secrets are not written into manifests.

## Implementation

- `scripts/enrich_pubmed_mesh.py`: PMID/PMCID normalization, PMCID conversion, PubMed XML parsing, descriptor/qualifier retention, persistent cache, JSONL enrichment, and sidecar manifest.
- Labels are derived only from explicit MeSH descriptor names through the shared metadata classifier.
- Provenance records NCBI provider, PMID/PMCID, retrieval time, and mapping version.
- `tests/test_enrich_pubmed_mesh.py`: ID parsing, MeSH parsing, AutoHM, cache-only behavior, and label/provenance fixture coverage.

## Operational boundary

This implementation has not made live NCBI requests, harvested the Common Pile PubMed dataset, approved the source, or assembled/trained the corpus. NCBI metadata enrichment is a separate stage and does not itself establish reuse rights for article text.

## References

- NCBI E-utilities usage and API-key policy: https://eutilities.github.io/site/API_Key/usageandkey/
- PubMed data download and XML access: https://pubmed.ncbi.nlm.nih.gov/download/
- PubMed XML DTD documentation: https://dtd.nlm.nih.gov/ncbi/pubmed/doc/out/190101/index.html
