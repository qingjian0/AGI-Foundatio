# Architecture Search V2 — 100 additional candidates

## Scope
V2 is an additive portfolio; V1 is unchanged. Candidate IDs are V2-001..V2-100. Ten families receive ten candidates each. Every candidate has an explicit primary mechanism, width profile, depth profile, and context length.

## Validation
- Candidate IDs: 100, unique: 100.
- Full family-plus-factor signatures: 100 unique; duplicates: 0.
- Missing primary factor values: 0.

## Execution boundary
All entries remain blueprints. This manifest does not claim that V2 factors are wired to executable runtime modules. Before training, compiler and model factory must explicitly implement each factor or reject it; then all 100 must pass graph compilation, exact parameter-count, forward, finite-gradient, and factor-effect audits. After G0 passes, run 100 candidates × seeds 17/29/43 = 300 training reports using the matched 1,000-step protocol, then combine V1 and V2 in a 200-candidate Pareto analysis.
