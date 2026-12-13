# AGI-100M Corpus Pipeline Audit — 2026-12-13

## Scope

This audit covers only the AGI-100M corpus and training-data pipeline in `qingjian0/AGI-Foundatio`. It does not cover the separate cognitive-architecture experiments.

Audited source revision: `b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727` (2026-12-10), which adds `.github/workflows/mixture-acquisition-parallel.yml`.

## Evidence-backed current state

### Existing pilot

GitHub Actions run `48503844139` completed successfully. Artifact `agi-100m-corpus-expansion-5k` was downloaded and inspected.

- Raw sources: 5,000 Chinese Wikipedia documents, 5,000 English Wikipedia documents, 5,000 English FineWeb-Edu documents.
- Bilingual selection: 5,000 Chinese + 5,000 English documents.
- Actual token count: 10,082,066 SentencePiece pieces including one EOS per document where available.
- Train: 9,658,589 tokens; validation: 201,794; test: 221,683.
- Tokenizer: `agi-bilingual-16k.model` (16K SentencePiece).
- Split counts: train 4,800 documents per language; validation/test 100 per language each.
- Pilot audit reports zero exact duplicate texts within each source and zero normalized exact-duplicate groups across sources.
- 239 records disagree between source-language metadata and the Unicode-script heuristic (182 zh→en, 57 zh→other); the manifest prefers source metadata and retains disagreement records for audit.
- All three source metadata sidecars show `license_review_status: pending`.

This is a successful bounded pilot, not a production corpus or evidence that the 2B-token target has been reached.

### Eight-category acquisition workflow

The new workflow defines eight parallel shards (max-parallel 8): zh-general, en-general, math-logic, code, science-tech, books-encyclopedia, education-tutorials, other-languages. Dataset revisions are pinned; each shard is bounded by record and byte caps; the assembly job counts actual tokens using the pilot tokenizer and emits an audit JSON artifact.

The workflow's intended target weights sum to 100%:
- zh-general 32%
- en-general 18%
- math-logic 10%
- code 12%
- science-tech 10%
- books-encyclopedia 8%
- education-tutorials 5%
- other-languages 5%

These are proposed mixture weights, not measured achieved proportions.

The latest workflow run lookup for the acquisition commit returned a Foundation validation run, not a successful eight-category acquisition run. Therefore the eight-category matrix has been committed, but its completed output has not been verified in this audit.

**Artifact-expiry dependency:** the assembly job downloads the pilot tokenizer from fixed workflow run `48503844139`. The referenced pilot artifact currently expires at `2026-12-17T08:22:56Z`. The workflow therefore has a near-term reproducibility deadline. Move the tokenizer into a durable versioned repository release/artifact or rebuild and publish it as a separately versioned, non-expiring corpus asset before that deadline; do not rely indefinitely on the current run ID.

## Pipeline implementation findings

The collector `scripts/collect_hf_corpus.py` already provides:
- streaming Hugging Face dataset reads at a pinned revision;
- deterministic buffered shuffle;
- bounded record and byte output;
- stable document IDs and content SHA256;
- source provenance, config, split, language and declared-license metadata;
- optional language, language-score, quality-score, score and toxicity filters;
- fail-closed behavior when an explicitly requested metadata filter has no usable value.

However, the eight-category workflow currently does not pass quality, language-score, or toxicity thresholds. The collector records license review as pending; it does not establish that a declared license has been independently reviewed. The pilot's zero exact-duplicate result does not test near-duplicates or cross-shard duplicates.

## Required next work, in order

### P0 — Make acquisition output auditable and reproducible
1. Run the eight-category workflow and retain the full run URL, job conclusions, artifact IDs, and per-category sidecars.
2. Validate all eight shards exist and are non-empty before assembly succeeds.
3. Record actual tokens, documents, bytes, source revision, tokenizer SHA256, data SHA256, seed, and filter configuration per shard.
4. Fail the release gate when any category is missing, tokenization fails, or required provenance fields are absent.
5. Remove the fixed dependency on the expiring pilot artifact before 2026-12-17.

### P0 — Quality and deduplication
1. Add normalized exact deduplication across all shards.
2. Add near-duplicate detection (for example, n-gram fingerprints plus MinHash/LSH) with a deterministic threshold and retained representative policy.
3. Add configurable language confidence and source quality filters only where the source actually supplies those fields; report rejected counts by reason.
4. Add structural checks for empty/short documents, malformed text, boilerplate, excessive repetition, and code/math format corruption.
5. Preserve pre-filter and post-filter counts so quality gains and data loss are measurable.

### P0 — Rights and provenance gate
1. Replace the single `pending` status with explicit states such as `unreviewed`, `reviewed_allowed`, `restricted`, and `rejected`.
2. Keep source-level license evidence and review notes in a versioned registry.
3. Do not include unknown or unreviewed sources in a release-ready training manifest.
4. Keep attribution/provenance fields through every transformation.

### P1 — Token-based mixture and split integrity
1. Compute target allocation from actual tokenizer output, not document counts.
2. Produce a final manifest with achieved vs target token shares and deviations.
3. Split by stable document identity before packing; deduplicate before split to prevent train/validation/test leakage.
4. Keep validation/test sources and near-duplicate clusters isolated from training.
5. Track domain, language and task-family composition separately from the top-level eight categories.

### P1 — Training-ready packaging
1. Build deterministic packed token shards with document-boundary/EOS policy documented.
2. Store tokenizer model/vocab hashes, corpus manifest, source registry, and preprocessing config beside the shards.
3. Add a small end-to-end smoke test: load shard → decode metadata → count tokens → sample batches.
4. Keep pilot, candidate, and release datasets in separate versioned manifests.

## Release criteria

A corpus release is not complete until:
- all eight categories have verified artifacts;
- actual token totals and achieved mixture are reported;
- deduplication and quality reports are generated;
- rights review has no unresolved source in the release manifest;
- split leakage checks pass;
- hashes and preprocessing configuration reproduce the same manifest.

## Current completion classification

- Pilot acquisition: completed and artifact inspected.
- Bilingual split and 16K tokenizer: completed for the 10M-token pilot.
- Eight-category parallel workflow: committed; successful execution not yet verified.
- Full-scale 2B-token corpus: not completed / not evidenced.
- Near-deduplication, production quality gates, rights-cleared release manifest: outstanding.
