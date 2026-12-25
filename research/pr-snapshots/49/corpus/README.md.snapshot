# Corpus policy

This directory defines and tracks training-corpus manifests; it does not imply that any dataset has already been collected or licensed.

Every corpus release must record:
- stable dataset ID and version;
- source URL or acquisition method and retrieval date;
- license and permitted use;
- language, domain, modality, and approximate size;
- preprocessing, filtering, deduplication, and encoding;
- train/validation/test split methodology and contamination controls;
- sensitive-data handling and exclusion rules;
- checksums or immutable object references for reproducibility.

Keep raw datasets and large binary artifacts out of Git unless their license, size, and repository policy explicitly permit it. Store manifests and deterministic preparation code here; reference external immutable dataset artifacts where appropriate.

Synthetic task generators must be versioned separately from evaluation sets. Never train on held-out test instances or leak generator answers into evaluation prompts.


## Release gate

A frozen release must pass `scripts/validate_corpus_release.py`. Generate a manifest with a stable `--dataset-id` and `--dataset-version`; the manifest records SHA-256 and record counts for each split. The gate requires source identity/URL, declared license and license URL, collection date, reviewer, and `license_review_status=verified`, then checks all three split files against their recorded checksums and counts. A verified status is a recorded human review declaration, not an automated legal determination. Synthetic fixtures and placeholder URLs are never production corpus evidence.


## Source registry

Start from `corpus/source-metadata.example.json` for shard/path-level metadata. This file is keyed by input path, basename, or `*`; it is a different format from `corpus/source-review-register.v1.json`, which is keyed by stable `source_id`.

Pass the ID-keyed human review register to filtering with `--source-review-register corpus/source-review-register.v1.json`. The filter joins each row by exact `source_id` and checks its source URL, declared license, pinned dataset revision, and config against the register. A status of `verified` is carried forward only when every field matches and a reviewer is recorded. Missing entries or mismatches remain `pending`. Do not pass the ID-keyed review register to `--source-metadata`.

Validate path-level metadata structure and input matching before filtering:

```bash
python scripts/validate_source_registry.py \\
  --metadata corpus/source-metadata.json \\
  --input raw/source-a.jsonl raw/source-b.jsonl \\
  --report data/source-registry-validation.json
```

The validator checks required identity/license fields, absolute HTTP(S) URLs, ISO collection dates, unique source IDs, review-status values, reviewer attribution for verified entries, and coverage for every input file. Use `pending` while review is outstanding; only the separate frozen-release gate accepts `verified`. Structural validation is not a license interpretation.
