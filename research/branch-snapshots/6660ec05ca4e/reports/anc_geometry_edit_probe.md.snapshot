# Nonorthogonal repeated-edit geometry benchmark (ANC)

Baseline commit: `b361c31ac2aa4a360e4efc81451dbd9c0bba97be`.

## Reproduction

Run `OPENBLAS_NUM_THREADS=1 python scripts/anc_geometry_edit_probe.py > geometry_edit_probe.json` using Python and NumPy 2.3.5. The checked-in JSON is the independent CPU reference run. It contains 63 seed/correlation/method rows plus aggregate results. Timing includes diagnostic checks; it is not kernel or model throughput. No GPU or formal training corpus was used.

## Design

For unit key k, memory S, and incoming value v, all methods use the same exact-correction update S' = S + u(v - k^T S), with k^T u = 1. Given past-key covariance C = 0.1 I + sum(k_i k_i^T), compare:

- Baseline u = k.
- Normalized diagonal and full covariance preconditioning.
- Full-covariance write directions projected along the line from k to the unconstrained optimum, using exact Euclidean spectral caps 1.05 and 1.2.
- True constrained quadratic minimizers under the same spectral caps. The constraint is ||u|| <= gamma at beta=1 since ||I-u k^T||_2 = sqrt(1+||u-k||^2). The Lagrange multiplier is found by monotone bisection: u(mu) = (C+mu I)^(-1) k / [k^T(C+mu I)^(-1) k]. An eigendecomposition makes bisection elementwise.

The exact constrained solver is a small CPU oracle, not a proposed fast GPU kernel. Existing native geometry scripts include a triangular bound and exact spectral line clipping; this probe distinguishes that clipping from an actual constrained optimizer, and measures repeated updates separately from untouched-key retention.

Each of three seeds (17, 29, 43) and each of three shared-component coefficients (0, 0.5, 0.9) runs 64 matched tables with 24 normalized nonorthogonal keys, key dimension 16, value dimension 8, and 128 edits after the initial 24 writes. Only the first 12 keys are eligible for edits. Methods share generated keys, values, and edit order. The reported correlation coefficient controls a shared Gaussian component before normalization; it is not a measured pairwise cosine.

## Hard checks

- Current key response matches the just-written value with absolute tolerance 1e-9, relative tolerance zero.
- Both orders of two distinct writes to the same key return the respective final value. This tests consecutive-write overwrite, not retention after unrelated writes.
- Finite state and results.
- For constrained methods the exact single-step spectral norm stays within the cap (+ numerical tolerance). Independently compare the closed form with explicit SVD on separate order-test matrices.
- For full covariance, clipping, and trust solver, the proposed write does not increase the instantaneous quadratic cost over the baseline. Diagonal preconditioning uses a different metric and is not forced to satisfy this claim.
- The constrained optimizer's objective is at most that of the feasible line-clipped direction with the same cap.

Default run passed 612,864 current-key response checks across all methods; maximum absolute current-key error was 5.3291e-15. These checks share matched data across methods and must not be counted as independently sampled tables.

## Observed results (average across three seeds at rho=0.9)

| Method | Untouched MSE | All-key MSE | Max observed single-step norm |
| --- | ---: | ---: | ---: |
| Delta | 1.759589 | 1.651368 | 1.000000 |
| Diagonal | 1.807645 | 1.535671 | 3.035080 |
| Full | 2.083177 | 1.096269 | 9.211083 |
| Line cap 1.05 | 1.711535 | 1.555418 | 1.050000 |
| Trust cap 1.05 | 1.708979 | 1.542386 | 1.050000 |
| Line cap 1.2 | 1.705450 | 1.477704 | 1.200000 |
| Trust cap 1.2 | 1.681694 | 1.447707 | 1.200000 |

There is no universal winner. At rho=0, untouched MSE is 1.526455 for Delta versus 1.890561 for trust cap 1.2; despite a lower instantaneous quadratic objective the trust solver can have worse end-of-stream retention. Full covariance at rho=0.9 improves all-key MSE but worsens untouched-key MSE and permits a much larger norm. None of these empirical MSE values is forced to beat the baseline.

## Limitations and follow-up

- Random vectors, artificial known boundaries, and an exact-correction unit gate; not learned language representations or AGI.
- 24 > 16 independent keys: fixed-rank state cannot exactly represent all arbitrary values simultaneously. Low aggregate error is not a proof of exact persistent memory.
- Traversing old values, current-value memory consistency, and global norm products across repeated edits are distinct objectives. A per-step bound gamma > 1 does not guarantee a bounded product over an arbitrary horizon.
- All-history covariance counts edit frequency, potentially favoring frequently edited keys over untouched keys. Next compare distinct-key, importance-weighted, and decayed covariance under a matched experiment.
- Current-key parity does not establish final exact latest-value retrieval for every key. The full final MSE explicitly measures that gap.
- Local CPU evidence only. No claims of GPU performance, kernel speed, language competence, or architecture promotion.

## Research references

- Interference-Aware DeltaNet for Streaming Data: https://arxiv.org/abs/2611.34985
- Preconditioned DeltaNet (ICML 2026): https://proceedings.mlr.press/v306/tumma26a.html
- OSDN: https://arxiv.org/abs/2605.13473
