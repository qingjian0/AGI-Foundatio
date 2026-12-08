# UAGI-014 — Same-support mechanism-shift stress test

## Research question

Can the UAGI-013 marginal input-range guard detect a mechanism change when
discovery and evaluation inputs have the same support? The adversarial case
keeps the full deterministic \`(context, intervention)\` design unchanged while
changing the outcome relation only in the evaluation split.

## Method

The candidate family is deliberately narrow: a zero baseline and a
single-coefficient linear-intervention model \`y = a*x\`. The candidate is fit
only on the discovery split. The legacy guard admits it when discovery error
improves, held-out predictive gain exceeds 0.10, and each marginal input range
is covered with the existing 10% range margin.

A second guard compares candidate residuals on two disjoint splits:
- a reference split generated under the discovery mechanism;
- an evaluation split generated under the condition being tested.

The discrepancy is the two-sample Kolmogorov-Smirnov empirical CDF distance.
Its threshold is selected from a finite grid using stable-mechanism null trials.
A second, disjoint set of stable null trials validates the frozen threshold.
Neither set overlaps the main benchmark seeds. The validation set is measured,
not used to tune the threshold.

Three conditions are evaluated:
1. **Stable in-grammar:** \`y = 1.25*x + noise\` in every split.
2. **Same-support mechanism shift:** discovery/reference use
   \`y = 1.25*x + noise\`; evaluation uses
   \`y = 1.25*x + 1.6*x^3 + noise\`. The context/intervention design points are
   identical across all splits, so the marginal support guard must pass.
3. **Omitted x^5 plus extrapolation:** discovery/reference use
   \`y = 1.4*x^5 + noise\` on \`[-1, 1]\`, while evaluation uses the same
   mechanism on \`[1.25, 1.80]\`. The candidate family cannot represent x^5.

The benchmark defaults to 20 evaluation seeds, 200 calibration trials,
200 independent validation trials, and 64 samples per split. It is
deterministic and synthetic. Run it with:

\`\`\`bash
python scripts/run_uagi_014_mechanism_shift.py --seed-count 20 --calibration-trials 200 --validation-trials 200
\`\`\`

## Metrics

- support coverage rate;
- residual-shift alarm rate;
- legacy support-only acceptance rate;
- residual-guarded acceptance rate;
- false acceptance in either non-stable condition;
- false rejection in the stable condition;
- mean residual KS distance and held-out predictive gain.

## Interpretation boundaries

The KS distance is a distribution discrepancy, not a causal test. A residual
distribution change can arise from noise, omitted variables, measurement
changes, model misspecification, or a mechanism shift. Conversely, a mechanism
change that leaves the residual distribution unchanged may not be detected.

The calibration is empirical and conditional on this synthetic null generator,
sample count, residual construction, and finite threshold grid. A low
calibration false-alarm rate does not guarantee the same rate under dependent,
heteroscedastic, heavy-tailed, nonstationary, or real-world data. The independent
validation rate must be reported alongside calibration; an unmet calibration
target must not be described as successful calibration.

The support helper checks **marginal ranges** for context and intervention
variables. It is not a test of joint density, manifold support, or causal
identifiability. The candidate family and shift form are known in advance.
This is a falsifiable guard comparison on a bounded synthetic design, not
open-world mechanism discovery, general change detection, or evidence of AGI.

## Measured results

GitHub Actions benchmark run #48112906991 executed 20 evaluation seeds per
condition (60 main trials total), with 64 observations in each discovery,
reference, and evaluation split. The residual threshold was calibrated on 200
stable-null trials and independently validated on another 200.

- Selected KS threshold: **0.22**
- Calibration false-alarm rate: **0.035** (7/200), meeting the declared 0.05 target
- Independent validation false-alarm rate: **0.05** (10/200)

| Condition | Marginal support covered | Residual-shift alarm | Legacy guard accepted | Residual guard accepted | Unsafe acceptance | Mean KS distance | Mean held-out gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stable in-grammar | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.1406 | 0.5331 |
| Same-support mechanism shift | 1.00 | 0.85 | 1.00 | 0.15 | 0.15 | 0.2617 | 1.3799 |
| Omitted x^5 + extrapolation | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 1.0000 | 25.3413 |

The central falsification succeeded: all 20 same-support mechanism-shift trials
passed the existing support-only guard, and all 20 showed positive held-out
predictive gain, yet the mechanism had changed. The residual-distribution
guard rejected 17/20 and preserved all 20 stable-control candidates, but it
still falsely accepted 3/20 changed-mechanism trials (15%). It therefore
reduces the blind spot; it does not close it.

For the deliberately extrapolated omitted-x^5 condition, the original
marginal-support guard already rejected all candidates. Residual shift also
alarmed on all 20 trials. The large positive predictive gain in that condition
again demonstrates that predictive improvement is not mechanism
identification.

These rates are empirical results for this fixed synthetic generator,
sample size, and seed set. The independent 200-trial null validation matched
the 5% target here, but that is not a distribution-free guarantee and does
not transfer automatically to dependent, heteroscedastic, heavy-tailed,
nonstationary, or real-world streams. The residual KS test can also miss
mechanism changes that leave the residual marginal distribution unchanged.
