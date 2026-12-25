# UAGI-004: Finite-sample uncertainty for latent-rate identification

## Research question

UAGI-003 identifies execution probability p and environment response probability q
from independently calibrated binary sensor rates. Its point estimates alone can
overstate certainty when calibration samples are small. UAGI-004 asks whether the
same model can report conservative finite-sample uncertainty and explicitly refuse
to identify p when the sensor's calibration uncertainty includes an uninformative
channel.

## Statistical model

Let:

- alpha = P(Z=1 | do(A=1)), the sensor sensitivity;
- beta = P(Z=1 | do(A=0)), the false-positive rate;
- z = P(Z=1), the observed positive rate;
- y = P(Y=1), the observed outcome-success rate;
- p = P(A=1), the latent execution probability;
- q = P(Y=1 | A=1), the environment response probability.

Under the binary model and conditional-independence assumptions:

    z = beta + (alpha - beta) p
    y = p q

The point estimators are inherited from UAGI-003. UAGI-004 computes Hoeffding
bounds for alpha, beta, z, and y. It allocates the total error probability across
four streams with a Bonferroni correction. By Hoeffding's inequality and the
union bound, the resulting rectangular region has at least the requested joint
coverage when samples are independent and bounded in [0, 1] within each stream.
The region is conservatively propagated through the nonlinear ratios.

## Self-criticism and refusal conditions

The implementation rejects the interval calculation when the calibration
uncertainty allows alpha-beta=0. In that case the sensor may be uninformative, so
the latent execution rate is not bounded by this calibration alone.

Hoeffding bounds are deliberately conservative, especially for small samples.
Ratio propagation over a rectangular set can be wider than a joint likelihood or
a carefully designed profile interval. The current bounds do not exploit the
pairing between sensor and outcome observations.

The coverage statement requires independent samples within each stream and a
stable target mean for each stream. It does not cover serial dependence, clustered
sampling, covariate shift, sensor drift, intervention leakage, or misspecified
binary mechanisms. Those are separate falsification targets, not silently
absorbed into this confidence statement.

## Tests

The regression tests verify coverage of a known synthetic parameter point,
monotonic widening under smaller sample sizes, rejection when uncertainty erases
sensor separation despite an informative point estimate, and confidence-level
validation. These are unit tests, not a real-world validation study or evidence
of AGI.

## Next falsification step

UAGI-005 should test calibration drift and correlated failures by splitting
time-ordered calibration observations, comparing early/late sensor performance,
and checking empirical coverage under controlled dependence and drift simulations.
