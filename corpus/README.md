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
