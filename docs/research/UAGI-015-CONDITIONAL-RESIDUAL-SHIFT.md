# UAGI-015 — Conditional residual and joint-input stress tests

## Research question

Can a mechanism change remain invisible to a detector that compares only the
marginal distribution of residuals? Can a separate guard detect changes in
multivariable input composition when each variable's marginal range is
unchanged?

UAGI-015 constructs two adversarial cases with a context variable
`c ∈ {-1, +1}` and an intervention variable `x ∈ {-1, +1}`.

## Conditions

1. **Stable control:** `y = c + ε`, where residual noise `ε` is balanced
   within context strata and randomly assigned across joint input cells.
2. **Conditional interaction shift:** `y = c + 0.5*c*x`. The residuals are
   exactly half `-0.5` and half `+0.5`, just as in the stable control, but
   their conditional means depend on the joint `(c, x)` cell.
3. **Joint input distribution shift:** the response remains `y = c + ε`, but
   the evaluation inputs occupy only the diagonal joint cells `c = x`.
   Both `c` and `x` still individually take values `-1` and `+1`; their
   marginal ranges are unchanged while their joint frequency distribution
   changes.

The candidate is the finite, predeclared context-only mechanism `ŷ = c`;
the baseline is `ŷ = 0`. In all conditions the candidate has a positive
held-out MSE gain. This deliberately demonstrates why predictive improvement
alone cannot validate a mechanism.

## Diagnostics

- **Marginal residual KS:** two-sample Kolmogorov-Smirnov distance between
  reference and evaluation residuals. In this balanced construction the
  marginal residual distributions are identical, including under the hidden
  interaction shift.
- **Conditional residual score:** maximum absolute mean residual across the
  observed joint `(c, x)` cells. It detects dependence that disappears when
  residuals are pooled across conditions.
- **Joint input total variation:** total variation distance between empirical
  frequency distributions over the four `(c, x)` cells. It detects
  reconfiguration that one-dimensional min/max support checks miss.

Each diagnostic threshold is chosen from a finite grid using independent
stable-null calibration trials. A second disjoint set validates each frozen
threshold. Main benchmark seeds use separate seed ranges. If a calibration
target is not met, `target_met` remains false; validation data are never used
to retune a threshold.

## Reproduction

```bash
python scripts/run_uagi_015_conditional_shift.py --seed-count 60 --calibration-trials 200 --validation-trials 200
```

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

## Measured results

GitHub Actions run #48116988703 executed 60 main trials: 20 per condition,
with 64 observations in each discovery, reference, and evaluation split.
Each diagnostic used 200 stable-null calibration trials and a separate
200-trial stable-null validation set. The main seeds were independent of both
null sets.

| Diagnostic | Threshold | Calibration false-alarm rate | Independent validation false-alarm rate |
|---|---:|---:|---:|
| Marginal residual KS | 0.000 | 0.000 (0/200) | 0.000 (0/200) |
| Conditional joint-cell residual mean | 0.188 | 0.020 (4/200) | 0.025 (5/200) |
| Joint-input total variation | 0.219 | 0.050 (10/200) | 0.040 (8/200) |

| Condition | Marginal support covered | Marginal KS alarm | Conditional residual alarm | Joint-input alarm | Legacy guard accepted | Combined guard accepted | Mean held-out gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stable control | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.000 |
| Conditional interaction shift | 1.00 | 0.00 | 1.00 | 0.00 | 1.00 | 0.00 | 1.000 |
| Joint input distribution shift | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.000 |

The adversarial result is exact in this balanced binary setup: stable and shifted
residuals each contain exactly half `-0.5` and half `+0.5`, so every main
trial has marginal residual KS distance 0. The marginal-KS-only guard accepts
all 20 conditional-interaction shifts and all 20 joint-input shifts despite
positive held-out gain. The conditional residual detector alarms on all 20
interaction shifts while preserving all 20 stable controls. The joint-input
TV detector alarms on all 20 joint-distribution shifts while preserving all
20 stable controls. The combined guard accepts all 20 stable controls and
rejects all 40 deliberately shifted trials.

This demonstrates two distinct blind spots in marginal residual comparison:
conditioning can change while the pooled residual law remains identical, and
the joint input frequency distribution can change while each input variable's
individual range remains identical. It is not a universal detection result.
The experiment uses a finite binary factorial design with a predeclared
candidate `ŷ = c`; its conditional and joint thresholds are empirical for
this generator and sample count. The marginal KS calibration is intentionally
degenerate (all balanced null residual distributions match exactly), making
this benchmark a constructed counterexample rather than a broad estimate of
KS performance.

The independent validation rates met the 0.05 target in these runs, but 200
trials do not provide a distribution-free guarantee. Results need replication
under continuous, high-dimensional, dependent, heteroscedastic, confounded,
and real-world data. Conditional residual dependence and joint-input TV are
diagnostics, not causal proofs.
