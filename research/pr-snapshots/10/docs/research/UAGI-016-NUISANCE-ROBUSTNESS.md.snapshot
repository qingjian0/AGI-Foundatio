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


## Measured results

GitHub Actions run #48119753891 used 20 main seeds, 64 observations per
split, and 200 calibration plus 200 independent validation trials for each
of the three nuisance regimes. The test suite reported 90 passed.

| Matched null regime | Calibration naïve union rate | Calibration family-wise rate | Validation marginal KS | Validation conditional residual | Validation joint-input TV | Validation naïve union | Validation family-wise |
|---|---:|---:|---:|---:|---:|---:|---:|
| IID | 12.5% | 4.5% | 2.5% | 8.5% | 3.0% | 13.0% | 3.5% |
| Heteroscedastic | 11.5% | 5.0% | 3.5% | 7.0% | 2.0% | 11.5% | 3.5% |
| AR(1), coefficient 0.65 | 10.0% | 4.5% | 7.5% | 2.5% | 3.0% | 11.5% | 5.0% |

The naïve union rate is the fraction of trials in which any individually
calibrated detector fires. The family-wise rate uses the standardized maximum
statistic calibrated on the same joint null trials. In this run, the observed
naïve union rate ranged from 10.0% to 12.5% in calibration and 11.5% to 13.0%
in independent validation. Family-wise calibration ranged from 4.5% to 5.0%;
independent validation ranged from 3.5% to 5.0%. The individual 5% detectors
did not each validate at exactly 5% in every regime (for example, conditional
residual validation was 8.5% in the IID regime and marginal KS was 7.5% in
the dependent regime). The result supports joint calibration for the
declared generator, not exact finite-sample control in all environments.

| Main condition | Marginal KS alarm | Conditional alarm | Joint-input alarm | Naïve union alarm | Family-wise alarm |
|---|---:|---:|---:|---:|---:|
| Stable IID null | 5% | 0% | 0% | 5% | 0% |
| Stable heteroscedastic null | 10% | 5% | 0% | 10% | 5% |
| Stable dependent-noise null | 5% | 0% | 0% | 5% | 0% |
| Latent confounder composition shift | 0% | 100% | 0% | 100% | 100% |
| Mechanism interaction shift | 0% | 100% | 0% | 100% | 100% |
| Joint covariate shift | 0% | 0% | 100% | 100% | 100% |

The latent-confounder and mechanism-interaction rows have exactly identical
observed score vectors in all 20 paired seeds: marginal KS 0, conditional
residual score 1/3, and joint-input TV 0. Both trigger an alarm in every trial.
This is not a success at causal identification; it is a constructive
non-identifiability result. With the latent variable unobserved, these
observational diagnostics cannot decide whether the cause was a shift in
latent confounder composition or a direct mechanism interaction.

The joint-covariate condition has unchanged response rule and marginal input
ranges, but joint-input TV is 0.5 and alarms in every trial. This is a
distribution-shift alert, not evidence that the response mechanism changed.

Validation rates are sample proportions from 200 trials. They are not
confidence guarantees. The family-wise procedure covers these three declared
statistics and the matched synthetic nulls only; additional tests, data
dependence, distribution mixtures, model selection, or real-world streams
would require a new calibration design.
