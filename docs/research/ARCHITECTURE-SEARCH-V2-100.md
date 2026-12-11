# Architecture Search V2 — 100 additional candidates

## Scope
V2 is an additive second portfolio. IDs V2-001..V2-100 are disjoint from V1. Every candidate uses the existing V1 family schemas and executable factor keys, exploring factor/profile combinations not present in V1.

## Validation gates
1. Generate V2 deterministically; validate 100 unique IDs, 10 candidates per family, and no factor-signature overlap with V1.
2. Compile all candidates through the existing G0 compiler.
3. Run exact parameter-count, forward, finite-gradient, and factor-effect audits.
4. Only after G0 passes, run 100 candidates × seeds 17/29/43 = 300 matched training reports.
5. Compare V1 and V2 in a 200-candidate Pareto analysis, retaining protocol and dataset provenance.

## Evidence boundary
All V2 entries remain blueprints until the G0 and G2 gates complete. No candidate is claimed as trained or ranked.
