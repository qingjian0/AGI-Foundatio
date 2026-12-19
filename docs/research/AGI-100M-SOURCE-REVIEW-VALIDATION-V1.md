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