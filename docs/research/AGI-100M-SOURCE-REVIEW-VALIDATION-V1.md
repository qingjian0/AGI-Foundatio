# Machine-readable corpus-source review workflow v1

## Artifacts

- `corpus/source-review-decisions-v1.json`: one row per active source plus explicit reserve/quarantine rows, pinned to the current registry and mixture Git blob SHA-1 values.
- `scripts/validate_source_review_decisions.py`: checks packet fingerprints, exact active/excluded source sets, source metadata pins, reviewer evidence fields, HTTPS evidence links, ISO review timestamps, SHA-256 evidence snapshot, and consistency with `approvals-v1.json`.

Registry license fields are evidence to inspect, not a decision. Pending is the initial state for all 14 active sources. Four non-mixture sources stay explicitly excluded/quarantined and cannot be promoted by this packet.

## Workflow

1. Review a source externally and record its evidence in the matching `review` object. Keep `decision: pending` until the review is complete.
2. For an approved source, fill the evidence fields and copy the matching approval identity/pin/evidence hash into `corpus/approvals-v1.json`.
3. Run the audit in report mode:

```bash
python scripts/validate_source_review_decisions.py --report reports/source-review-audit-v1.json
```

4. The report lists missing fields and pin mismatches per source. Pending and rejected/deferred rows remain in the queue.
5. The production `prepare_corpus.py` entry point now invokes this evidence validator in strict mode before reading staged source records. It records the review-packet SHA-256/Git blob SHA-1 and per-source evidence hashes in the corpus release manifest. The 100M trainer rechecks those fingerprints and approval records before training.

6. Run the explicit command first for a readable review report; require all active sources:

```bash
python scripts/validate_source_review_decisions.py --strict-approved
python scripts/validate_corpus_plan.py --strict-approved
```

The first command provides a readable preflight report. The second retains the source-plan gate; corpus preparation and the 100M trainer independently enforce the evidence packet and its fingerprints. No stage infers permission from public access, a dataset tag, or registry text.

## Status contract

- `valid_pending_review`: packet matches current pins; one or more source decisions remain pending/rejected/deferred.
- `invalid`: packet is stale/malformed, or a completed decision is missing evidence or disagrees with registry/approval manifest.
- `all_active_sources_approved`: all 14 active decisions have complete evidence and matching approval-manifest records.

This is a machine-checkable review record; actual source evidence must be examined and entered by a human. The existing 2B-byte corpus contract remains unchanged.
