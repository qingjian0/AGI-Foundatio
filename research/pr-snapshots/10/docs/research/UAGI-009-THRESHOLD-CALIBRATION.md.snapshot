# UAGI-009 — Empirical threshold calibration and held-out validation

## Motivation

UAGI-008 found that the current demonstration thresholds produced excessive
first-alarm rates even under stationary IID synthetic noise. UAGI-009 adds a
small calibration utility rather than silently changing thresholds.

## Implemented contract

- `calibrate_threshold` receives explicit null sequences and a finite candidate
  grid, and selects the smallest threshold whose empirical trial-level alarm
  rate is at or below the requested target.
- If no candidate meets the target, it returns the largest candidate with
  `target_met=False`; it never labels a failed calibration as successful.
- `validate_threshold` evaluates a frozen threshold on caller-supplied
  held-out null sequences.
- Both APIs require equal, positive sequence horizons and finite observations.

## Statistical boundaries

The calibration rate is an in-sample empirical proportion, not a confidence
bound or guarantee for future data. The caller must keep calibration and
validation sequences disjoint. A finite grid can only select among its
candidates. Calibration under IID Gaussian null data does not transfer
automatically to autocorrelated, heteroscedastic, heavy-tailed, nonstationary,
or adversarial streams.

A target of 0.05 over a 300-observation horizon is a per-sequence probability
of at least one alarm, not a per-observation false-alarm probability. This
distinction must remain explicit when comparing thresholds.

## Next falsification work

1. Generate calibration and validation sequences from independent seed sets.
2. Report binomial uncertainty intervals around held-out false-alarm rates.
3. Calibrate on IID nulls and deliberately validate on AR(1) and
   heteroscedastic nulls to measure transfer failure.
4. Measure detection power and delay on separate shifted streams; do not tune
   and score on the same streams.
5. Add dependence-aware null resampling only after the IID baseline is audited.

These utilities improve experimental discipline; they do not establish
universal statistical guarantees or AGI capability.
