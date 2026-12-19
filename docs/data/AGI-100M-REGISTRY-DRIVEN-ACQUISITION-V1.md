# AGI-100M Registry-Driven Acquisition Pipeline v1

Status: implemented as a bounded, approval-gated acquisition workflow. It is not a full-corpus collection run.

## Source of truth

The workflow reads the active source IDs from:
- `corpus/mixture-v1.json` allocations;
- source metadata and pinned revisions from `corpus/source-registry-v1.json`;
- human approvals from `corpus/approvals-v1.json`.

It does not maintain a second hard-coded dataset/config/license matrix. Only active sources with a complete `decision: approved` entry are eligible for export. Every export uses the existing `scripts/export_hf_dataset.py`, which independently checks the approval, public access marker, and pinned revision.

## Execution

- Trigger: workflow dispatch, or relevant changes pushed to the research branch.
- Parallelism: at most 8 source jobs.
- Default pilot cap: 10,000 exported records per approved source.
- Override: workflow-dispatch input `max_records`, which must be a positive integer.
- Outputs: one artifact per source containing normalized JSONL and its export manifest.
- Audit: downloaded shards are checked by `scripts/audit_corpus_staging.py`; the JSON report is retained for 90 days.

## Release boundary

This workflow produces bounded staging samples only. It does not approve sources, satisfy full byte quotas, assemble the 2B-byte corpus, or start model training. An incomplete staging audit is retained as an audit result, not represented as a release-ready corpus. The formal assembly path remains `scripts/prepare_corpus.py` after all source approvals and exact staging quotas are satisfied.

## Current baseline

At implementation time the approval manifest contains zero approved active sources. The planner therefore emits an empty matrix and the collection/audit jobs are skipped. No dataset download occurs until human approval records are added.

## Plan report artifact

Every successful planning job writes and uploads `agi-100m-acquisition-plan.json` (90-day retention), including when no sources are eligible. The report records the workflow run/commit, SHA-256 hashes of the three input manifests, active source IDs and byte quotas, pinned dataset metadata, approval state, and the resulting eligible matrix. A successful planner with an empty matrix is explicitly labeled `blocked_no_approved_sources`; it is not a collection success or a corpus release.
