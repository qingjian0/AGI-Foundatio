# AGI-10M corpus source and mixture plan v1

**Status:** source catalogue and deterministic preparation pipeline are implemented; the corpus has not been collected. The approval manifest is empty and ingestion remains locked until each source is individually reviewed and approved.

## 1. Unit and target

The current training system uses an identity UTF-8 byte tokenizer with vocabulary size 256. Therefore this plan defines **2,000,000,000 UTF-8 bytes = 2,000,000,000 byte tokens**. It does not claim 2B SentencePiece/BPE tokens.

| Category | Share | Target bytes |
|---|---:|---:|
| Chinese | 35% | 700,000,000 |
| English | 20% | 400,000,000 |
| Code | 15% | 300,000,000 |
| Math and logic | 10% | 200,000,000 |
| Science and technology | 10% | 200,000,000 |
| General web | 5% | 100,000,000 |
| Books and encyclopedia | 3% | 60,000,000 |
| Other | 2% | 40,000,000 |
| **Total** | **100%** | **2,000,000,000** |

This is an initial 10M/100M pretraining mixture hypothesis. It is not established as globally optimal. Since the training byte tokenizer counts bytes, Chinese characters use multiple byte tokens; category shares are byte shares, not character shares.

## 2. Pinned candidate sources

The 18-entry registry stores the dataset ID, immutable revision, config/split, category, access state, license basis, allowed record-level licenses, required fields, and handling notes.

| Category | Planned source | Quota |
|---|---|---:|
| Chinese | FineWeb2 Simplified Chinese config | 550 MB |
| Chinese | FineWeb2 Traditional Chinese config | 150 MB |
| English | FineWeb-Edu | 250 MB |
| English | FineWeb2 English | 150 MB |
| Code | Common Pile Stack V2, explicit repository-license allowlist | 300 MB |
| Math/logic | Common Pile arXiv papers, CC0/CC-BY-4.0 records | 160 MB |
| Math/logic | Common Pile LibreTexts, selected record licenses | 40 MB |
| Science/technology | Common Pile PubMed CC0/CC-BY-4.0 records | 120 MB |
| Science/technology | Common Pile arXiv abstracts | 40 MB |
| Science/technology | Common Pile USGPO, explicit public-domain record provenance | 40 MB |
| General web | Common Pile News, CC-BY-4.0 records | 100 MB |
| Books | Library of Congress records with public-domain/CC-BY provenance | 40 MB |
| Books | Project Gutenberg US public-domain records | 20 MB |
| Other | FineWeb2 multilingual long-tail selector excluding Chinese and English | 40 MB |

The amounts above are byte quotas (decimal MB = 1,000,000 bytes). The source registry includes reserve-only or quarantined entries for Wikipedia, gated MathPile Commercial, OpenWebMath, and CodeParrot GitHub Code Clean; these are not part of the 2B target mixture.

## 3. License and source handling

- FineWeb2 and FineWeb-Edu are listed with ODC-BY dataset metadata. Their source pages originate from web crawls; keep source URLs/language metadata and require a source-level review before use.
- Common Pile Stack V2, arXiv, PubMed, News, LibreTexts, USGPO, Library of Congress, and Project Gutenberg have record-level metadata or source-card caveats. The pipeline uses explicit per-source allowlists and rejects missing/unknown/non-allowlisted license values.
- CC-BY-SA, GFDL, NC, ND, unknown, and unrecognized licenses are not silently admitted by the default allowlists.
- Wikipedia is reserve-only because attribution/share-alike obligations need separate review.
- MathPile Commercial is reserve-only: the Hub marks it gated and the connected account did not have access during source discovery.
- OpenWebMath is quarantined due to the missing explicit license field in the inspected Hub metadata.
- CodeParrot GitHub Code Clean is quarantined: a dataset-level Apache tag is not treated as a blanket license for all upstream code files. Common Pile Stack V2 is preferred because it carries per-repository license metadata.

A repository revision pin guarantees a reproducible source snapshot, not that all upstream content is automatically cleared for every use. The approvals file requires a named reviewer, date, license basis, permitted use, and approval ID. It is empty by default.

## 4. Pipeline

1. Review and add an approval entry for each source to `corpus/approvals-v1.json`.
2. Stream the pinned source revision with `scripts/export_hf_dataset.py` to local JSONL staging. This requires the optional `datasets` package.
3. Stage one file named `<source_id>.jsonl` per source. Each row includes `source_id`, `document_id`, `text`, license metadata where required, source URL and language. Math/science sources also require a precomputed `domain_label` matching the source registry; unclassified documents are rejected rather than silently routed into a category.
4. Run `scripts/prepare_corpus.py`. It checks source approvals and record licenses, applies Unicode NFC and newline normalization, exact global SHA-256 deduplication, source-specific byte quotas, and byte-balanced weighted interleaving.
5. The output is created only when every source reaches its exact quota. The release manifest records input hashes, pinned revisions, approval IDs, per-source rows/quota, final corpus size, and final SHA-256.
6. Pass the corpus path to `scripts/run_agi_10m_matched_matrix.py`. The training runner re-hashes the corpus and records its digest in every candidate/seed report.

Raw JSONL, temporary spool files, SQLite dedup databases, final corpora and model checkpoints are not committed to Git.

## 5. Adaptive mixture policy

The initial mixture is static. `scripts/adaptive_mix_weights.py` implements an offline phase-wise proposal from each category's current held-out loss divided by its own baseline loss. It applies EMA smoothing (0.20), clamps the relative multiplier (0.5–1.5), and limits each proposed change to at most 2 percentage points before normalization.

This does not compare raw losses across unlike domains, does not alter the current pinned mixture, and does not perform live online sampling. The adaptive path remains disabled until at least three seeds and per-category held-out metrics are available.

## 6. Commands

Audit the exact plan (no downloads):

~~~bash
python scripts/validate_corpus_plan.py
~~~

Stream a source only after adding its approval entry:

~~~bash
python scripts/export_hf_dataset.py --source-id fineweb2_zh_hans --output-dir /data/agi-staging --max-records 100000
~~~

Prepare a corpus release after all staged source quotas are complete:

~~~bash
python scripts/prepare_corpus.py --inbox /data/agi-staging --output /data/agi-corpus-v1.bin --manifest /data/agi-corpus-v1.manifest.json
~~~

Generate a phase-wise mix proposal from per-category metric JSON:

~~~bash
python scripts/adaptive_mix_weights.py --baseline-losses /data/baseline.json --current-losses /data/current.json --output /data/mixture-proposal.json
~~~

## 7. Completion status

- Source registry: 18 candidate sources pinned/described.
- Main 2B mix: 8 categories, shares sum to 100%, quotas sum exactly to 2,000,000,000 bytes.
- Sources allocated to main mix: 14.
- Human source approvals: 0.
- Corpus bytes collected: 0.
- Corpus release manifest: not generated.
- AGI-10M matched-budget training runs: 0.

The next collection gate is source-by-source human review and adding approval entries; a valid arithmetic plan is not evidence that the corpus exists.
