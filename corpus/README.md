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


## AGI-10M corpus pipeline v1

- `source-registry-v1.json` pins Hugging Face dataset revisions and records access/license treatment.
- `mixture-v1.json` defines a 2,000,000,000 UTF-8 byte-token target, not a BPE-token target.
- `approvals-v1.json` is intentionally empty until human source review is recorded.
- `scripts/validate_corpus_plan.py` audits exact category/source quotas and approval coverage.
- `scripts/export_hf_dataset.py` streams a pinned HF dataset revision to local JSONL staging, only after source approval.
- `scripts/prepare_corpus.py` applies source and record-level allowlists, NFC normalization, global SHA-256 deduplication, exact source quotas and weighted byte interleaving.
- `scripts/adaptive_mix_weights.py` writes phase-wise mixture proposals from per-category held-out loss ratios. It does not modify the current mixture or run an online sampler.

Large raw/processed corpora must remain outside Git. A release is a byte corpus plus a SHA-256 manifest and source-level metadata. No source is considered approved merely because its Hub repository is public or has a dataset-level license tag.
