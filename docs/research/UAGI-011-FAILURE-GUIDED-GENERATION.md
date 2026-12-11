# UAGI-011 — Failure-guided candidate generation

## Question

Can prediction failures guide generation of a previously absent mechanism
candidate, rather than merely selecting from a researcher-supplied pool?

## Bounded method

`failure_guided_generation.py` defines an explicit finite feature grammar:
context main effects, intervention main effects, context/intervention
interactions, and squared intervention terms. For each term, it fits a
single residual-correction coefficient on discovery cases:

`alpha = sum(phi_i * residual_i) / sum(phi_i^2)`

The generated predictor is incumbent prediction plus alpha times the feature.
Terms with zero energy are skipped. An optional normalized residual-correlation
threshold prunes weak terms.

## Leakage and falsification controls

- Candidate fitting consumes discovery cases only.
- Held-out cases are passed separately to UAGI-010's evaluator.
- The evaluator selects on discovery and admits only after held-out improvement.
- The grammar, feature names, and threshold are explicit and finite.
- This is not unrestricted invention, symbolic reasoning, or proof of causal
  identification. A feature can correlate with residuals without being causal.

## Tests and next benchmark

Tests cover interaction recovery, held-out acceptance, invalid inputs, and
degenerate features. The next rigorous comparison should use multiple seeds and
equal candidate/evaluation budgets against random grammar-term selection and a
fixed hypothesis pool, reporting held-out gain, candidate recall, cost, and
false admission rate. Until that benchmark exists, no superiority claim is made.

## Acceptance boundary

A candidate is considered generated only when its feature term was produced
by this algorithmic grammar rather than supplied as a complete mechanism.
It is considered useful only if it independently improves held-out cases.
