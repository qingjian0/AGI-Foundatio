# ANC adaptive ridge gate — opt-in CPU reference

## Status

This change adds a selectable experimental memory module to the ANC integration branch; default ScalableANC behavior remains unchanged. Existing ScalableANC defaults remain unchanged. It is not the formal 100M ANC-Omega training model and is not selected as the production memory backend.

## Recurrence

For normalized key k, bounded observation weight beta in (0,1) and learned scalar forgetting lambda in [0.9, 0.9999], maintain FP64 sufficient statistics A and B:

- A' = lambda A + (1-lambda) alpha I + beta k k^T
- B' = lambda B + beta k u^T
- r = q^T solve(A', B')

A begins at alpha I. For valid states, the recurrence preserves A >= alpha I because lambda is bounded below 1, alpha is positive, and beta k k^T is positive semidefinite. The implementation uses a serial Cholesky solve. It does not claim a fused or parallel ridge kernel.

The learned gate reuses the decay channels already present in the StableMemory projection. The fixed-gate control has the same parameter count, projection layout, initialization and state representation as the adaptive candidate. The recurrence state differs from StableMemory: it stores a KxK regularized Gram matrix and a KxV cross-covariance, both FP64. It is not a drop-in checkpoint migration.

## Matched CPU pilot

Source: CPython commit 60403a5409ff2c3f3b07dd2ca91a7a3e096839c7.
Training document SHA-256: 63064d9dbec912a6d0e89089b16544e5488fbdc06293be4fa8df3c64d37739f0.
Held-out document SHA-256: e5da06f2db7559a6539f9a8f48f3ceaa4395f82800160f48f8c4208f4be57c27.

Configuration:
- Width 32, 2 layers, group dimension 8, memory dimension 8.
- 24,530 parameters in both variants.
- 500 updates, context 32, batch 2, 32,000 training bytes per run.
- Same initialization and sampled training offsets for fixed and adaptive variants within each seed.
- Three seeds: 17, 29, 53.
- Python 3.11, PyTorch CPU on GitHub-hosted runners, one CPU thread.

| Seed | Fixed BPB | Adaptive BPB | Adaptive minus fixed | Fixed seconds | Adaptive seconds |
|---:|---:|---:|---:|---:|---:|
| 17 | 4.243603 | 4.239197 | -0.004406 | 10.376 | 11.890 |
| 29 | 4.089144 | 4.087869 | -0.001275 | 14.747 | 16.527 |
| 53 | 4.105924 | 4.104043 | -0.001882 | 13.075 | 14.518 |
| Mean | 4.146224 | 4.143703 | -0.002521 | 12.733 | 14.312 |

The adaptive gate produced a small, directionally consistent held-out BPB improvement in this controlled pilot, with approximately 12.4% longer training time. This is a promising research signal, not a claim of general memory or language-model superiority. The sample is small, CPU-only, and far below the formal 100M scale.

Original experiment run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/51149004084

## Promotion decision

- Keep adaptive ridge opt-in and retain the fixed StableMemory/ChunkedMemory defaults.
- Use the new integration-branch workflow to reproduce the 3-seed fixed/adaptive comparison under pinned Python 3.12 and PyTorch 2.6 CPU.
- Require GPU and larger-scale validation before making throughput or 100M-scale claims.
- Do not merge the historical adaptive-ridge research branch wholesale; only the isolated module, model wrapper, tests, script, workflow and evidence record are ported.
