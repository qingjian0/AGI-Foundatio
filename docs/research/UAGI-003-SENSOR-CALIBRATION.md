# UAGI-003: Independent sensor calibration

**Status:** executable estimator and unit tests added; no empirical sensor or trained-agent result is claimed.

## Question

Can execution probability p and environment response probability q be separated when only final success Y is observed? Under the binary model:

- A ~ Bernoulli(p)
- Y | A=1 ~ Bernoulli(q)
- Y | A=0 = 0

the marginal success rate is P(Y=1)=p q. Observing Y alone identifies only the product.

Introduce a binary sensor Z with:

- alpha = P(Z=1 | do(A=1))
- beta = P(Z=1 | do(A=0))

If alpha and beta are calibrated independently and alpha != beta:

- P(Z=1) = beta + (alpha-beta)p
- p = (P(Z=1)-beta)/(alpha-beta)
- q = P(Y=1)/p

## Implementation

src/agi_ai/identifiability.py implements:

- calibrate_sensor: empirical alpha/beta estimates from known-on and known-off calibration trials;
- estimate_execution_environment_rates: method-of-moments estimates of p and q;
- explicit rejection of weak sensor separation, malformed binary data, unpaired observations, and rates incompatible with the assumed model.

Run tests with:

    python -m pytest tests/test_identifiability.py

## Assumptions and limitations

1. Calibration labels must come from a trusted intervention channel independent of the sensor under test.
2. Calibration and evaluation sensor behavior must be stationary; drift is not modeled here.
3. The binary structural model must be correctly specified.
4. The estimator uses plug-in empirical rates. It does not yet propagate finite-sample uncertainty or provide confidence intervals.
5. A high-quality sensor is not assumed: weak separation is explicitly rejected.
6. Passing unit tests verifies implementation contracts only. It does not validate assumptions in a real environment or demonstrate autonomous causal discovery.

## Next falsification experiments

- Vary calibration sample size and report interval coverage.
- Inject sensor drift after calibration.
- Introduce correlated sensor/executor failures.
- Add a model-family-out condition and verify that the estimator abstains rather than forcing p/q estimates.
- Compare against outcome-only estimation and oracle-known alpha/beta.
