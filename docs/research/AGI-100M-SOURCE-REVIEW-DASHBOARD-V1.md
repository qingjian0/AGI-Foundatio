# AGI-100M source review dashboard

## Purpose

`scripts/render_source_review_dashboard.py` renders the pinned source-decision packet, active source registry and approval manifest into one deterministic Markdown review aid. It is read-only: it does not change source decisions, create approvals, or change the corpus release state.

## Reproduce

    python scripts/render_source_review_dashboard.py --as-of 2026-12-20 --output reports/source-review-dashboard-v1.md
    python scripts/validate_source_review_decisions.py --report reports/source-review-audit-v1.json

The renderer checks registry metadata alignment and consistency between active decisions and approval-manifest rows. The source-review validator remains authoritative for packet fingerprints, evidence requirements and strict approval status.

## Human review fields

For each active source, the report lists its pinned dataset/revision/config/split, category quota, upstream card, license/terms evidence, record-level license requirements and allowlist, required fields/domain label, source-evidence snapshot/hash, current decision, and missing human-review fields.

The reviewer must document the exact upstream terms clause, content rights, attribution obligations, filtering policy, reviewer identity/date, unique approval ID, allowed use, exclusions and decision rationale. Record-level sources additionally need an explicit record-license/provenance policy.

## Current repository facts

The current registry contains 18 rows: 14 active mixture sources and 4 reserve/quarantine entries. All 14 active decisions are pending and `approvals-v1.json` contains zero approvals. The planned active source quota is 2,000,000,000 UTF-8 bytes. A dashboard render or non-strict validator success does not release the corpus; strict source validation and trainer release checks remain required.

## Test boundary

Unit tests cover source/registry mismatch detection, orphan approval detection, duplicate-source rejection, category quota aggregation and record-level review gaps. GitHub Actions renders the live 14-source packet and uploads it as an artifact.