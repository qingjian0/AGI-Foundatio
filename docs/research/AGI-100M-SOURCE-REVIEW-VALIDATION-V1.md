# Machine-readable corpus-source review workflow v1

## Artifacts

- `corpus/source-review-decisions-v1.json`: one row per active source plus explicit reserve/quarantine rows, pinned to the current registry and mixture Git blob SHA-1 values.
- `scripts/validate_source_review_decisions.py`: checks packet fingerprints, exact active/excluded source sets, source metadata pins, reviewer evidence fields, HTTPS evidence links, ISO review timestamps, SHA-256 evidence snapshots, and consistency with `approvals-v1.json`.

Registry license fields are evidence to inspect, not a decision. All 14 active sources start as pending. Four non-mixture sources remain reserve/quarantined.

## Workflow

1. Review each source's pinned upstream evidence. Fill the matching `review` object and keep its decision pending until the review is complete.
2. For an approved source, fill the required evidence, then copy matching identity, source pins and evidence fields into `corpus/approvals-v1.json`.
3. Print source-by-source gaps:

```bash
python scripts/validate_source_review_decisions.py --report reports/source-review-audit-v1.json
```

4. Before preparation, require all source decisions and plan entries:

```bash
python scripts/validate_source_review_decisions.py --strict-approved
python scripts/validate_corpus_plan.py --strict-approved
```

5. The production `prepare_corpus.py` entry point independently invokes the evidence validator in strict mode before processing staged records. It writes review-packet SHA-256/Git blob SHA-1 and each source's evidence hash into the release manifest. The 100M trainer rechecks the packet fingerprints, approvals and source evidence before training.

Neither command infers permission from public access, a dataset tag, or registry text. The existing 2B-byte corpus contract remains unchanged.

## Status contract

- `valid_pending_review`: packet matches current pins; one or more sources remain pending/rejected/deferred.
- `invalid`: packet is stale/malformed or a completed decision is missing evidence or disagrees with the registry/approval manifest.
- `all_active_sources_approved`: all 14 active decisions have complete evidence and matching approval-manifest records.

This is a machine-checkable review record; source evidence must be examined and entered by a human.

## Verification record (2026-12-20)

Against the PR #59 head at the time of verification (`d53295bc0e4a61ed9b3f8adea59a9c894e4a8385`):

- `python -m compileall -q scripts/validate_source_review_decisions.py scripts/validate_corpus_plan.py scripts/prepare_corpus.py scripts/train_agi_100m_linear_attention.py`: passed.
- `validate_source_review_decisions.py` in non-strict mode: `valid_pending_review`; 18 registry rows, 14 active, 4 excluded, zero approvals, no pin or schema errors.
- `validate_corpus_plan.py` in non-strict mode: `valid_plan_pending_human_approvals`; 2,000,000,000 target bytes, 14 active sources, zero approvals.
- Both strict validators exited nonzero as expected and named all 14 pending source approvals.
- The 100M training entry point and end-to-end training were not executed in this environment; PyTorch is unavailable locally. No GitHub Actions run was recorded for the current PR #56/#57/#59 heads at verification time.

These checks validate source-packet and plan consistency only. They do not approve a source, release a corpus, or establish model training capability.


## Evidence snapshot batch (2026-12-20)

Pinned source-card evidence is now attached to all 14 active source rows while every decision remains pending:

- [FineWeb family snapshot](https://github.com/qingjian0/AGI-Foundatio/blob/9616ac6ef874a9a9dd7e96a73efae8fb8a39ed5c/docs/research/AGI-100M-FINEWEB-SOURCE-EVIDENCE-2026-12-20.md) — 5 sources; SHA-256 `bd85bc14262df6711058040e28e1e962ec285034f49e6ad8a748391c2fdaa683`.
- [Common Pile snapshot](https://github.com/qingjian0/AGI-Foundatio/blob/8e5a9a7ac14a8497749778216b17892421118dd2/docs/research/AGI-100M-COMMON-PILE-SOURCE-EVIDENCE-2026-12-20.md) — 9 sources; SHA-256 `f9da30f161ba542325a585ee203859f6eea43b333892b9e4d7417133f4f5f2c9`.

The validator passed after these evidence URIs and hashes were written. It reports `valid_pending_review`, 0 approved, 14 pending, 0 errors. Strict mode still fails on those 14 pending decisions by design. The snapshot batch records source evidence and machine-checkable provenance; it does not make human decisions or approve corpus use. Common Pile entries retain per-record license/provenance filtering requirements. FineWeb entries retain the unresolved original-page rights and attribution review.


## Pending-evidence validator check (2026-12-20)

The validator now checks optional evidence attached to `pending` rows: supplied source-card and terms links must be HTTPS, and a supplied evidence snapshot URI/hash must be a valid pair. This does not turn a pending decision into an approval.

Verification against the 14-source packet:

- `python -m compileall -q scripts/validate_source_review_decisions.py`: passed.
- Current packet: `valid_pending_review`, 14 pending, 0 errors.
- Negative check with one FineWeb snapshot hash removed: validator returned `invalid` and identified `fineweb_en`.
- Snapshot contents were independently SHA-256 checked against all 14 packet entries; 5 FineWeb and 9 Common Pile references matched.


## Record-license normalization fix (2026-12-20)

The corpus preparer now recognizes explicit versioned Creative Commons URLs embedded in Common Pile metadata. It leaves bare `CC BY` unversioned and generic `Public Domain` jurisdiction-neutral, so neither is silently promoted to an allowlisted version/jurisdiction. Exact SPDX-like identifiers continue to normalize as before.

Verification:

- `python -m unittest tests.test_prepare_corpus_licenses -v`: 5 passed.
- `python -m compileall -q scripts/prepare_corpus.py tests/test_prepare_corpus_licenses.py`: passed.
- The existing pytest-based `tests/test_corpus_pipeline.py` could not be imported in this environment because pytest is not installed; its runtime suite remains unverified.
