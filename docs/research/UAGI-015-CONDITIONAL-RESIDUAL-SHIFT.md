# UAGI-015 — Conditional residual and joint-input stress tests

## Research question

Can a mechanism change remain invisible to a detector that compares only the
marginal distribution of residuals? Can a separate guard detect changes in
multivariable input composition when each variable's marginal range is
unchanged?

UAGI-015 constructs two adversarial cases with a context variable
\`c ∈ {-1, +1}\` and an intervention variable \`x ∈ {-1, +1}\`.

## Conditions

1. **Stable control:** \`y = c + ε\`, where residual noise \`ε\` is balanced
   within context strata and randomly assigned across joint input cells.
2. **Conditional interaction shift:** \`y = c + 0.5*c*x\`. The residuals are
   exactly half \`-0.5\` and half \`+0.5\`, just as in the stable control, but
   their conditional means depend on the joint \`(c, x)\` cell.
3. **Joint input distribution shift:** the response remains \`y = c + ε\`, but
   the evaluation inputs occupy only the diagonal joint cells \`c = x\`.
   Both \`c\` and \`x\` still individually take values \`-1\` and \`+1\`; their
   marginal ranges are unchanged while their joint frequency distribution
   changes.

The candidate is the finite, predeclared context-only mechanism \`ŷ = c\`;
the baseline is \`ŷ = 0\`. In all conditions the candidate has a positive
held-out MSE gain. This deliberately demonstrates why predictive improvement
alone cannot validate a mechanism.

## Diagnostics

- **Marginal residual KS:** two-sample Kolmogorov-Smirnov distance between
  reference and evaluation residuals. In this balanced construction the
  marginal residual distributions are identical, including under the hidden
  interaction shift.
- **Conditional residual score:** maximum absolute mean residual across the
  observed joint \`(c, x)\` cells. It detects dependence that disappears when
  residuals are pooled across conditions.
- **Joint input total variation:** total variation distance between empirical
  frequency distributions over the four \`(c, x)\` cells. It detects
  reconfiguration that one-dimensional min/max support checks miss.

Each diagnostic threshold is chosen from a finite grid using independent
stable-null calibration trials. A second disjoint set validates each frozen
threshold. Main benchmark seeds use separate seed ranges. If a calibration
target is not met, \`target_met\` remains false; validation data are never used
to retune a threshold.

## Reproduction

\`\`\`bash
python scripts/run_uagi_015_conditional_shift.py --seed-count 60 --calibration-trials 200 --validation-trials 200
\`\`\`

The default has 60 main trials (20 per condition), 200 independent calibration
trials, 200 independent validation trials, and 64 observations per split.

## Interpretation boundaries

This is a deliberately constructed binary, balanced, synthetic experiment.
It demonstrates a logical limitation of marginal residual checks; it does
not prove that the conditional-cell statistic is a general mechanism-change
test. The selected candidate and the interaction form are known in advance.
Finite-grid empirical calibration depends on the stated null generator and
sample count; it is not distribution-free and need not transfer to dependent,
heteroscedastic, nonstationary, continuous, or real-world data.

A conditional residual association can be caused by confounding, measurement
changes, omitted covariates, or noise dependence as well as a causal
mechanism change. Joint-input total variation measures a change in observed
cell frequencies, not causal identifiability. It can be insensitive when
continuous support is high-dimensional or poorly sampled. Neither statistic
proves causation. The experiment is a falsifiable diagnostic benchmark, not
open-world mechanism invention or evidence of AGI.

## Result status

Numerical results are added after the CI benchmark executes on the final
commit. All reported false-alarm and detection rates must include their
calibration/validation sample sizes and condition denominators.
