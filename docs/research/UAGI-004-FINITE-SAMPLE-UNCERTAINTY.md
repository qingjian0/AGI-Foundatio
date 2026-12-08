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

The point estimators are inherited from UAGI-003. UAGI-004 computes Wilson score
intervals for alpha, beta, z, and y. It allocates the total error probability
across four intervals with a Bonferroni correction, so the rectangular region has
at least the requested joint coverage under the stated sampling assumptions.
That region is conservatively propagated through the nonlinear ratios.

## Self-criticism and refusal conditions

The implementation rejects the interval calculation when the calibration
uncertainty allows alpha-beta=0. In that case the sensor may be uninformative, so
the latent execution rate is not bounded by this calibration alone.

The intervals are conservative. They do not exploit dependence between paired
sensor and outcome observations, and ratio propagation over a rectangular set can
be wider than a joint likelihood or a carefully designed profile interval.

The guarantee requires independent, stationary Bernoulli sampling within each
calibration/observation stream. It does not cover serial dependence, clustered
observations, covariate shift, sensor drift, intervention leakage, or misspecified
binary mechanisms. Those are separate falsification targets, not silently
absorbed into this confidence statement.

## Tests

The regression tests verify coverage of a known synthetic parameter point,
monotonic widening under smaller sample sizes, rejection when uncertainty erases
sensor separation, and validation of the confidence level. These are unit tests,
not a real-world validation study or a proof of AGI.

## Next falsification step

UAGI-005 should test calibration drift and correlated failures by splitting
time-ordered calibration observations, comparing early/late sensor performance,
and checking whether nominal intervals achieve their advertised coverage under
controlled dependence and drift simulations.
