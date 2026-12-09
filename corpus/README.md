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
