# UAGI-008 — Statistical stress testing for sequential change detection

## Research question

Do the UAGI-006 CUSUM and Page-Hinkley implementations remain useful when the
observation process violates the simple stationary, independent-noise intuition
often used when selecting thresholds?

## Implemented benchmark

`agi_ai.change_point_benchmark.run_change_detection_benchmark` runs fixed,
reproducible trials over five processes:

| Process | Ground truth | Stress exposed |
|---|---|---|
| stationary_iid | no mean change | baseline false alarms |
| abrupt_mean_shift | mean changes at the midpoint | abrupt detection and delay |
| gradual_mean_drift | mean ramps after midpoint | slow-change sensitivity |
| autocorrelated_null | stationary AR(1), coefficient 0.8 | serial dependence |
| heteroscedastic_null | zero mean, variance doubles | variance-only shift |

Each scenario is evaluated with the same explicit CUSUM and Page-Hinkley
settings. Metrics are empirical per-trial false-alarm rate, detection rate for
scenarios with a known mean change, and conditional median detection delay.

## Interpretation rules

- A threshold is not a universal false-alarm guarantee. The reported rates are
  conditional on the synthetic process, sample length, seed, and fixed settings.
- A variance-only change is deliberately not labeled a mean-change detection
  success. An alarm there may expose sensitivity to model misspecification.
- The gradual-drift midpoint is the declared onset, not the point at which the
  drift reaches its final magnitude.
- Median delay is conditional on detected trials; always read it together with
  detection rate to avoid hiding misses.
- The benchmark uses synthetic Gaussian processes. It does not establish
  robustness on real streams, heavy tails, adversarial data, or changing
  covariates.

## Reproduction

Run:

```bash
python -c "from agi_ai.change_point_benchmark import benchmark_as_dicts; import json; print(json.dumps(benchmark_as_dicts(trials=100, length=300, seed=20261208), indent=2))"
```

The benchmark is intentionally outside the fast CI gate at full scale. CI tests
check deterministic reproducibility, metric semantics, and input validation.

## Falsification criteria and next work

1. If null false-alarm rates materially rise under AR(1) or variance changes,
   reject any claim that the current fixed thresholds are generally calibrated.
2. If gradual-drift detection is poor despite acceptable abrupt-shift behavior,
   reject the assumption that abrupt-change sensitivity transfers to slow drift.
3. Repeat over a declared grid of seeds, thresholds, autocorrelation strengths,
   and drift slopes before making comparative claims.
4. Add block-bootstrap or dependence-aware calibration only after the failure
   surface is measured; do not retrofit thresholds to one favorable seed.

This contribution is a measurement harness, not a claim that the monitors have
passed statistical calibration or that AGI capability has improved.

## Initial measured result (fixed settings; synthetic only)

A 100-trial, 300-observation reproduction with seed `20261208` was run
using the benchmark's current detector settings:
CUSUM `target_mean=0, allowance=0.25, threshold=5`; Page-Hinkley
`delta=0.05, threshold=5`.

| Process | Detector | False-alarm rate | Detection rate | Median delay |
|---|---|---:|---:|---:|
| stationary IID | CUSUM | 1.00 | — | — |
| stationary IID | Page-Hinkley | 1.00 | — | — |
| abrupt mean shift | CUSUM | 0.95 | 0.05 | 4 |
| abrupt mean shift | Page-Hinkley | 1.00 | 0.00 | — |
| gradual mean drift | CUSUM | 0.89 | 0.11 | 35 |
| gradual mean drift | Page-Hinkley | 1.00 | 0.00 | — |
| autocorrelated null | CUSUM | 1.00 | — | — |
| autocorrelated null | Page-Hinkley | 1.00 | — | — |
| heteroscedastic null | CUSUM | 1.00 | — | — |
| heteroscedastic null | Page-Hinkley | 1.00 | — | — |

These results are a strong negative finding for these *particular fixed
settings*: both monitors alarmed in every stationary IID trial within 300
observations. In the shift scenarios, pre-change alarms dominated, so the
first-alarm detection rates were correspondingly low. The conditional median
delay must not be read in isolation (CUSUM's four-observation delay is based
on only 5% or 11% of trials).

The benchmark therefore does **not** support calling these thresholds
calibrated. Next work must calibrate thresholds against a declared in-control
horizon and target false-alarm probability, then evaluate power and delay on
independent seeds. Dependence-aware calibration is a separate requirement;
these synthetic results are not universal guarantees.
