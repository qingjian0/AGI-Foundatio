# AGI-100M Corpus Curation Results — 2026-12-11

## Status

The acquisition, filtering, deduplication, deterministic split, SentencePiece token counting, and artifact publication workflow completed successfully.

- Workflow: [Run 48709244802](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48709244802)
- Source commit: `af044aa6f482454a6dd47635422fcfb3e460c5dd`
- Training candidate artifact: `16493425651`, 2,061,282,550 bytes, SHA-256 `98c879e7de3755c3403c77a6f1bd15b62bf406084a32a65653b9296dc370106b`
- Audit/provenance artifact: `16492756772`, 3,601,369 bytes, SHA-256 `6829ddab6b2e00e00892a3f84e7168bcec5578e269dc06ea92e486d80cce803b`

This is a **provisional training candidate**, not a release-ready corpus.

## Corpus size and split

| Metric | Count |
|---|---:|
| Raw records scanned by privacy filter | 1,886,760 |
| Privacy-quarantined records | 34,156 |
| Records entering deduplication | 1,852,604 |
| Exact duplicates removed | 174,612 |
| Near duplicates removed | 96,582 |
| Length-filtered | 42,374 |
| Encoding-filtered | 776 |
| Train documents | 1,507,332 |
| Validation documents | 15,480 |
| Test documents | 15,448 |
| Total retained documents | 1,538,260 |
| SentencePiece tokens including per-document EOS | 1,561,960,999 |

Token split:
- Train: 1,530,582,625 (97.99%)
- Validation: 15,457,773 (0.99%)
- Test: 15,920,601 (1.02%)

Tokenizer model SHA-256: `f3634fe460d204d679d5d5365df94c7e99137d5a6b90a05b0bf30ba20dc9668f`.

## Language and domain composition

### Language token share

| Predicted language | Tokens | Share |
|---|---:|---:|
| English | 1,231,546,446 | 78.85% |
| Chinese | 251,424,407 | 16.10% |
| Mixed Chinese/English | 77,283,619 | 4.95% |
| Other | 1,313,184 | 0.08% |
| Mixed | 393,343 | 0.03% |

### Primary category token share

| Category | Tokens | Share |
|---|---:|---:|
| Math/logic | 422,235,710 | 27.03% |
| Chinese general | 326,943,454 | 20.93% |
| English general | 281,899,822 | 18.05% |
| Code | 228,059,864 | 14.60% |
| Books/encyclopedia | 113,575,105 | 7.27% |
| Education/tutorials | 71,161,482 | 4.56% |
| Other languages | 65,707,697 | 4.21% |
| Science/technology | 52,377,865 | 3.35% |

### Source concentration

| Source | Tokens | Share |
|---|---:|---:|
| allenai/dolma3.5_pool | 1,039,457,219 | 66.55% |
| wikimedia/wikipedia | 440,518,559 | 28.20% |
| CShorten/ML-ArXiv-Papers | 34,786,161 | 2.23% |
| microsoft/orca-math-word-problems-200k | 29,607,356 | 1.90% |
| RimshaAIWizard/armanc_scientific_papers_arxiv_dataset | 17,591,704 | 1.13% |

The source mix is concentrated: the two largest sources contribute 94.75% of all tokens. This should be considered when evaluating diversity and domain generalization.

## Automated quality-score distribution

| Score bucket | Documents |
|---|---:|
| 70+ | 1,453,166 |
| 40–69 | 85,082 |
| Below 40 | 12 |

These are pipeline scores, not human-verified quality labels. A high automated score must not be interpreted as proof of factual accuracy, educational value, originality, or rights clearance.

## Human audit status

The audit package contains a deterministic stratified sample of 711 records across 17 predicted-language × predicted-domain strata. The sample uses expansion weights equal to stratum population divided by sample size.

**The 711 records are not yet human-labeled.** The `audited_language`, `audited_domain`, and audit-note fields are blank throughout the exported sample. Therefore, no weighted label accuracy, precision, recall, or category-confusion result can yet be reported. The audit workflow is prepared, but human review remains outstanding.

## Privacy and source-rights status

- 34,156 records were quarantined by email/private-IP/credential regex screening.
- Quarantine entries include source file, line, source ID, finding tags, and record hash.
- The scanner explicitly does not comprehensively detect names, postal addresses, or phone numbers.
- Quarantined rows are flagged for review; they are not all confirmed personal-data records.
- Five source datasets are registered.
- Zero of the five sources have a verified license review status in the artifact.
- Source metadata records declared license strings and pinned revisions, but does not independently establish downstream rights or required attribution.

## Release blockers

The curation report itself sets `release_ready=false`. The remaining blockers are:

1. Human quality audit and weighted label metrics.
2. Source-license and attribution review for every source/config.
3. Privacy review beyond regex detection, including quarantine triage.
4. Benchmark contamination checks.
5. Validation of predicted category labels and final proportions.

## Next execution sequence

1. Complete a weighted human audit and publish confusion matrices by language/domain stratum.
2. Review source rights and required attribution; exclude unresolved sources from any release-ready subset.
3. Inspect and disposition privacy quarantine records, then add stronger PII checks.
4. Run contamination checks against the project's held-out benchmarks.
5. Recompute the manifest and token counts after any removals.
6. Only then freeze a release candidate and start the 0.1B training pipeline with the verified manifest.

## Reproducibility

The audit package contains:
- `curation-report.json`
- `human-audit-report.json`
- `human-audit-sample.jsonl`
- `privacy-scan-summary.json`
- `privacy-quarantine.jsonl`
- `source-metadata.json`
- `filtered/manifest.json`
- `filtered/token-counts.json`

The training split SHA-256 is `6df4094d2bd16f8adb948ddbca2d33a6b58f75d08d031c4746d7ecb64278c672`; validation is `c296076a9316dee250e946f38b15e0833bc0708db8ce3e89118ab8b887f3a0e2`; test is `c8a47e6a6372209b9da69430d7cec9c96cf30a529412591afd6966ef8bf12cc1`.
