# AGI-100M Chinese/science source candidate pilot — measured results (2026-12-18)

## Run identity and scope

- PR: #30
- Branch HEAD used for the report: `b0e0876240b180e46e60ae8cdfdc728064dd4d7b`
- Workflow run: `50291983871`
- Candidate aggregate artifact: `17227930994`
- Candidate sources: six pinned dataset shards; this is a candidate-source sample, not a frozen training corpus.

## Collection and integrity

The workflow completed all six expected shards and the assembler validated all six:

| Shard | Dataset | Records | Bytes | Declared license |
|---|---|---:|---:|---|
| fineweb2-cmn | HuggingFaceFW/fineweb-2 / cmn_Hani | 10,000 | 52,852,540 | ODC-BY |
| fineweb2-hq-cmn | epfml/FineWeb2-HQ / cmn_Hani | 10,000 | 51,588,513 | ODC-BY |
| chineseweb2-highquality | Morton-Li/ChineseWebText2.0-HighQuality | 10,000 | 36,264,161 | Apache-2.0 |
| ultrafineweb-zh | openbmb/Ultra-FineWeb / zh | 10,000 | 47,620,432 | Apache-2.0 |
| cc-zh | TiWu-Lab/CC-zh | 2,000 | 7,164,603 | ODC-BY |
| scientific-papers-3 | scientifi-papers/scientific-papers / papers-3 | 2,000 | 37,178,134 | CC-BY-4.0 |
| **Total** | **6 shards** | **44,000** | **232,668,383** | — |

All six shard hashes, record counts, byte counts, metadata sidecars, and expected shard names passed the candidate-pilot assembler. After NFKC + collapsed-whitespace exact deduplication, the audit population contains 43,837 documents; 163 duplicates were removed. No cross-category duplicates were observed in this sample.

The source-level declared license values are metadata only. All six `license_review_status` values remain `pending`; none of these candidate records is approved for formal pretraining by this run.

## Stratified human-audit sample manifest

- Population: 43,837 deduplicated documents.
- Sample: 180 documents, 30 per source/config stratum.
- Sampling: deterministic reservoir sampling after NFKC/whitespace exact deduplication.
- Seed: `20261213`.
- Every sampled document's content hash was verified against its source text.
- Audit report status: `sample_manifest_only_pending_human_review`.
- All 180 rows still have blank `audited_category`, `audited_source_relevance`, `audited_language`, `audited_quality`, and `audit_notes`.

This is a valid sample manifest, not a completed human review. No human quality score, source relevance rate, or classifier precision/recall can be inferred yet.

## Automated language diagnostic of the 180 sampled texts

A separate diagnostic counted Unicode Han characters and ASCII alphabetic characters in the sampled text. This is a coarse screening statistic, not a language-identification model and not a human annotation.

| Source stratum | n | Median text length (characters) | Median Han-character share | Samples with Han share below 20% |
|---|---:|---:|---:|---:|
| HuggingFaceFW/fineweb-2 | 30 | 836 | 82.3% | 0 |
| epfml/FineWeb2-HQ | 30 | 863 | 84.8% | 0 |
| Morton-Li/ChineseWebText2.0-HighQuality | 30 | 908 | 85.5% | 0 |
| TiWu-Lab/CC-zh | 30 | 689 | 85.1% | 0 |
| openbmb/Ultra-FineWeb | 30 | 963 | 81.0% | 0 |
| scientifi-papers/scientific-papers | 30 | 13,819 | 0.0% | 30 |

All 30 sampled scientific-paper records had more than 50% ASCII alphabetic characters and 0% Han characters by this diagnostic. Titles/text include English and Dutch examples, including historical/OCR-like material. This means the source's `science-tech` category and the document's language must be represented as separate dimensions. Do not count this shard as Chinese-language science merely because it is a science/technology source.

The five Chinese-oriented source strata show strong Chinese-character presence in this small sample. This does not establish document quality, factual reliability, rights, or the language distribution of the full source population.

## Data-mixture implications

1. Preserve at least two independent labels: `content_category` (e.g. science-tech) and `language` (e.g. zh, en, nl, mixed).
2. Route scientific papers into the science/technology category while assigning their language independently. If the target requires Chinese-first science, add a separate Chinese scientific-source acquisition track rather than relabeling this multilingual shard.
3. Keep source and underlying-work rights review separate from declared dataset license metadata.
4. Do not convert the 44,000 candidate records directly into training tokens or a corpus quota. First complete deduplication against the existing corpus, document-level language/quality checks, tokenizer-based token counts, contamination checks, and source review.
5. Annotate the 180-row sample before using it to calibrate quality filters or weighted mixture feedback.

## Next gates

- Complete human annotations for the 180 sampled documents and publish per-source weighted estimates.
- Run document-level language identification on the full six-shard sample; preserve mixed-language and uncertain labels.
- Review the dataset license and underlying-content provenance for each source.
- Deduplicate the candidate union against the existing AGI-100M corpus and report source overlap.
- Retokenize with the pinned project tokenizer and report actual token contribution by language × content category.
- Keep the corpus release gate false until all applicable review and validation gates pass.

## Reproducibility

- Workflow: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50291983871
- Candidate aggregate artifact: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50291983871/artifacts/17227930994
- Source-pilot summary schema: `agi-100m-source-candidate-pilot-summary-v2`
- Human-audit report schema: `agi-100m-acquired-mixture-human-audit-v1`
