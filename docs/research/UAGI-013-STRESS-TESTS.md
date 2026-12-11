# UAGI-013 — Noise, contamination, and hypothesis-space failure

## Research question

Can the bounded candidate-search pipeline remain calibrated when observations
are noisy, a minority of outcomes are contaminated by outliers, or the true
mechanism is absent from the declared grammar?

## Conditions

- `noisy_in_grammar`: context/intervention interaction with Gaussian noise
  (standard deviation 0.35).
- `contaminated_in_grammar`: squared intervention effect with Gaussian noise
  (standard deviation 0.15) and 10% additive outliers of magnitude 5.
- `omitted_x5_extrapolation`: fifth-power intervention mechanism, deliberately
  absent from the candidate grammar, with held-out intervention magnitudes
  outside the discovery range.

Each seed/condition uses 48 discovery and 48 held-out cases. In-grammar conditions use independent samples from the same intervention range; the omitted-mechanism condition deliberately shifts held-out intervention magnitudes outside the discovery range. All strategies
receive the same K candidate fits. The contaminated condition uses a fixed
five-iteration Huber-like weighted fit; other conditions use least squares.
Randomness is deterministic per seed and condition.

## Strategies and guard

The benchmark compares residual-energy guided ranking, random grammar-term
sampling, and a fixed main-effect pool. A candidate is accepted only if it first improves the discovery score, the
held-out intervention values remain within the observed discovery support, and
the held-out score improves by a caller-declared minimum margin. Held-out data is not used to select terms or
fit coefficients; it is used once as a validation gate.

The benchmark separately reports whether the true term is in the grammar,
whether it was recovered, discovery admission, positive held-out gain, support
overlap, guarded acceptance, and false acceptance. An omitted true term is never counted as
recovered, even if a proxy feature improves prediction.

## Important limits

This is a controlled synthetic stress test. The fixed held-out gate is an
evaluation protocol, not a deployable guarantee: repeated tuning against the
same held-out split would leak information. A positive predictive gain does not
prove causal identification. The finite grammar and known synthetic data do
not demonstrate open-ended discovery. Results should be interpreted by
condition and across seeds, not pooled into a single success rate.

## Reproduction

```bash
python scripts/run_uagi_013_stress.py --seed-count 20 --candidate-budget 2
```
## Validation note

The fixed baseline pool uses the exact grammar identifiers `context:c` and
`intervention:x`. An initial CI run exposed a mismatch between shorthand
labels and the actual `FeatureTerm.name` values, which produced an empty
candidate list. The identifiers were corrected; the corrected head is being
revalidated. Do not use the earlier failing run as evidence of benchmark
validity.
The first corrected stress run completed all 71 tests, both benchmark commands,
and all existing smoke checks. Ruff then identified two unused imports in the
new stress module; those imports have been removed and the final head is being
re-run through CI.
The stress implementation uses exact `FeatureTerm.name` identifiers for all
four in-grammar features. The support-overlap guard allows a 10% margin around
the observed discovery range to avoid rejecting ordinary same-range samples
solely because of finite-sample extrema; deliberate shifted-range tests remain
outside this margin. A unit test now checks each feature's numeric mapping.

## Default stress results (20 seeds; run #117)

The run used K=2, a 0.25 held-out MSE-gain threshold, 48 discovery and 48
held-out cases per seed/condition, and 20 trials per strategy in each
condition (180 strategy-condition trials total).

| Condition | Strategy | Target recall | Positive held-out gain | Guarded acceptance | Support rejection |
|---|---|---:|---:|---:|---:|
| Noisy, true term in grammar | Failure-guided | 1.00 | 1.00 | 0.30 | 0.05 |
| Noisy, true term in grammar | Random | 0.45 | 0.65 | 0.00 | 0.05 |
| Noisy, true term in grammar | Fixed pool | 0.00 | 0.35 | 0.00 | 0.05 |
| 10% outlier contamination | Failure-guided | 1.00 | 1.00 | 0.90 | 0.00 |
| 10% outlier contamination | Random | 0.45 | 0.60 | 0.45 | 0.00 |
| 10% outlier contamination | Fixed pool | 0.00 | 0.50 | 0.00 | 0.00 |
| True x^5 term omitted; shifted range | Failure-guided | 0.00 | 1.00 | 0.00 | 1.00 |
| True x^5 term omitted; shifted range | Random | 0.00 | 0.75 | 0.00 | 1.00 |
| True x^5 term omitted; shifted range | Fixed pool | 0.00 | 1.00 | 0.00 | 1.00 |

The omitted-mechanism result is the central falsification: all three strategies
showed positive predictive gain on the shifted held-out range, despite the true
x^5 mechanism being absent from the grammar. The support-overlap guard rejected
all such candidates (100% support rejection, 0% acceptance). This is evidence
that predictive improvement alone is insufficient for mechanism identification.
It is not proof that the guard detects every form of misspecification: the
support guard only catches the deliberately shifted input range used here.

The noisy and contaminated results are also conditional on this synthetic
generator and the fixed random seeds. The guided strategy's higher recall is
not an open-world claim; its true feature is present in the grammar. Run #117
passed tests, both benchmark commands, existing smoke checks, and Ruff after
the UAGI-013 implementation corrections. Final-head validation is tracked
separately in the current CI run.
