# Geometry-only online spectral-budget selection

Parent experiment: `84510056892d729b9cdc9e8d8719127e5e56939e`. This extends the repeated-edit geometry diagnostic, not the language model.

## Preregistered policies

The spectral-cap selection does not access target values, query labels, future keys, the evaluation set size or measured evaluation errors. It uses the normalized current key k, the uncentered preceding-key covariance H = C - ridge I, prior write count m, and key dimension d. Fixed caps 1.05 and 1.2 are controls. The adaptive maximum increase is fixed at 0.2, with dimension-aware warmup m/(m+d).

Local geometry score = clip((k^T H k / m - 1/d)/(1-1/d), 0, 1).

Global geometry score = clip((||H||_F^2 / m^2 - 1/d)/(1-1/d), 0, 1).

For either score s, gamma = 1 + 0.2 s m/(m+d). When m=0, gamma=1. All policies use identical writes and exact current-key correction. Compare radial clipping with true KKT-constrained optimal write directions at each cap, alongside unconstrained-baseline Delta u=k (spectral norm 1).

The global score is a normalized anisotropy statistic of all past writes, not a calibrated probability of memory failure. Repeated writes influence it.

## Reproduce

`OPENBLAS_NUM_THREADS=1 python scripts/anc_geometry_adaptive_probe.py > anc_geometry_adaptive_probe.json`

Independent NumPy 2.3.5 CPU run. Four loads (8/16/24/48 keys, d=16), three shared-component coefficients (0/.5/.9), three seeds (17/29/43), 32 matched tables, 128 edits to the first half of keys, 8-dimensional random values, ridge 0.1. There are 12 capacity/geometry cells and 9 methods, 324 method-seed rows. No candidate was tuned to the reported labels. Previous benchmark's dataset generator is reused.

## Hard results

- All 324 rows passed.
- 1,575,936 current-key response comparisons passed; max absolute error 3.5527e-15. These comparisons share matched data across methods; not independent tables.
- Maximum positive analytic spectral-cap violation 1.3323e-15, below 1e-9 tolerance.
- Independently check explicit SVD at initial, final-initialization, and final-edit steps. Maximum SVD-vs-formula error 1.3323e-15.
- Every true constrained solution satisfied the instantaneous objective inequality vs its corresponding line-clipped feasible solution.
- Neither held-out MSE nor untouched-key MSE is forced to improve.

## Results: equal cell weights

| Method | Untouched MSE | All-key MSE | Mean cap | Max step norm |
|---|---:|---:|---:|---:|
| Delta | 1.487950 | 1.226731 | 1.000000 | 1.000000 |
| Clip fixed 1.05 | 1.396669 | 1.099285 | 1.050000 | 1.050000 |
| Clip fixed 1.2 | 1.364873 | 1.012918 | 1.200000 | 1.200000 |
| Clip online local | 1.407298 | 1.092377 | 1.060842 | 1.169858 |
| Clip online global | 1.395773 | 1.086247 | 1.061386 | 1.166825 |
| Trust fixed 1.05 | 1.468653 | 1.122681 | 1.050000 | 1.050000 |
| Trust fixed 1.2 | 1.455206 | 1.039632 | 1.200000 | 1.200000 |
| Trust online local | 1.464993 | 1.107638 | 1.060842 | 1.169858 |
| Trust online global | 1.456400 | 1.103234 | 1.061386 | 1.166825 |

The global online clip improves Delta by about 6.20% (untouched MSE) and 11.45% (all-key MSE); its improvements cover 7/12 and 11/12 cells respectively. Compared with fixed clip 1.05 it has slightly lower aggregate MSE, but higher mean cap. Fixed clip 1.2 has better aggregate MSE, with a looser cap. Thus no dominance over all controls.

For online global, mean assigned cap by shared-component coefficient: 1.016200 (0), 1.046237 (0.5), 1.121721 (0.9). This verifies the geometry-dependent cap trend on this synthetic setup; it does not calibrate semantic prediction confidence.

## Counterexamples

At 48 keys, d=16, rho=0, Delta untouched/all MSE = 1.875/1.421; online global clip = 1.967/1.438. The adaptive route worsens both metrics despite a tight mean cap of about 1.006. At 24 keys, rho=0, true trust with fixed cap 1.2 also worsens untouched retention relative to Delta. The instantaneous convex objective is therefore not a guarantee of end-of-stream retention. The previous geometry report's negative result is preserved.

## Limits and next experiment

This is a diagnostic of explicit random-vector associations with known keys and values, not learned representations, natural-language reasoning, or a full-model benchmark. No GPU performance measurement, training throughput, or architecture promotion. Mean cap is an exposure statistic, not a certificate on products of transitions. The controller does not know which keys should be retained. A future registered experiment can use a deduplicated or weighted covariance observable from prior keys, with a fixed memory budget, to compare frequency bias against geometry-only selection. The actual code can be optimized only after a matched accuracy/cost comparison; the current batched eigensolver is a correctness oracle.
