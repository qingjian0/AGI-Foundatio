# UAGI-016 — Nuisance-matched and family-wise robustness

## Research questions

1. Do residual and joint-input diagnostics retain their null behavior under
   heteroscedastic and serially dependent noise?
2. Does running several nominal 5% diagnostics inflate the trial-level alarm
   probability?
3. Can observational diagnostics distinguish a causal mechanism shift from
   a change in an unobserved confounder's conditional distribution?

## Design

Three independent nuisance-matched null regimes are evaluated:
- IID Gaussian residual noise with constant scale.
- Heteroscedastic Gaussian noise whose scale depends on the observed
  context/intervention cell, while conditional mean remains zero.
- AR(1)-style residual noise with coefficient 0.65 and independently sampled
  observed inputs.

Each regime gets its own calibration set and independent validation set.
Three scores are individually calibrated: marginal residual KS, maximum
shared-cell conditional residual mean difference, and joint-input total
variation. A family-wise detector standardizes each score by its own frozen
threshold, takes the maximum, and calibrates that maximum on the same joint
null trials. This is empirical family-wise calibration for the declared
generator, not a distribution-free guarantee.

Three deterministic adversarial conditions are compared:
1. **Latent confounder composition shift:** the structural response remains
   y = c + 0.5*z; only z conditional on x changes from balanced within each
   observed cell to z = x.
2. **Mechanism interaction shift:** the evaluation response becomes
   y = c + 0.5*c*x.
3. **Joint covariate shift:** response remains y = c + noise; each input
   retains the same marginal range, but evaluation observations occupy only
   diagonal joint cells c = x.

The confounder and interaction cases are deliberately constructed to have
identical observed (c, x, y) score vectors. Without observing z, randomized
interventions, or extra identifying assumptions, these causal explanations
are observationally indistinguishable in this experiment.

## Reproduction

    python scripts/run_uagi_016_robustness.py --seed-count 20 --calibration-trials 200 --validation-trials 200

Defaults: 20 main seeds, 200 calibration and 200 independent validation trials
per noise regime, and 64 observations per split.

## Interpretation boundaries

A threshold calibrated under IID noise should not be assumed valid under
heteroscedastic or dependent noise. The family-wise maximum addresses
multiplicity only for the three declared diagnostics and the declared null
generator.

A detector alarm means an observed statistic changed; it does not say why.
The latent-confounder and interaction-shift cases intentionally produce
identical observed scores. Distinguishing them requires additional variables,
interventions, or explicit assumptions.

These are finite synthetic tests, not causal identification, a general
robustness guarantee, or evidence of AGI. Continuous and high-dimensional
covariates, missing cells, stronger dependence, regime mixtures, measurement
error, and real-world data remain untested.

## Result status

Measured results will be added after the CI benchmark, with calibration and
validation denominators and family-wise false-alarm rates for each regime.
