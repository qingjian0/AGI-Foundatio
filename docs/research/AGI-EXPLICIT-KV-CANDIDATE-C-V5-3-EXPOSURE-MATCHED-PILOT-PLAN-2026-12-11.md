# Candidate C v5.3 Exposure-Matched Pilot

Date: 2026-12-11

## Motivation

The complete v5.2 3×3 matrix completed execution and checkpoint validation, but achieved only 57/1,152 (4.95%) train sequence EM and 3/864 (0.35%) OOD sequence EM. This is a training-fit failure as well as a generalization failure.

A key protocol difference from v5.1 was optimization exposure:
- v5.1 trained against all 896 grouped training examples on every optimizer step for 1,200 steps (about 1,075,200 query-example exposures).
- v5.2 sampled 16 examples per step for 1,200 steps (19,200 query-example exposures), about 150 expected exposures per each of 128 maps.
- v5.2 also used a larger key space (1,000 four-byte keys) and multi-byte variable-length values, so the exposure difference is a plausible contributor, not a proven sole cause.

## Pilot question

Does matching v5.1's approximate per-example exposure count materially improve v5.2 train fit and OOD sequence retrieval when all other v5.2 data-generation and model settings remain unchanged?

## Protocol

- Model seed: 17.
- Dataset seed: 20261215.
- Train maps: 128.
- OOD maps: 32 per fact-count bucket (2/4/8), 96 total.
- Batch size: 16 maps.
- Optimizer steps: 9,600.
- Expected total query-example exposures: 153,600.
- Expected average exposure per train map: 1,200.
- Learning rate: 0.001 (same as v5.2).
- Model: same tied-weight autoregressive byte decoder, exact 129,600 parameter budget.
- Data generator, 4-fact training split, OOD fact-count buckets, latest-write update, UTF-8 encoding, and six controls remain unchanged.
- New reporting: first training loss, final training loss, last-100-step mean loss, total query-example exposures, and average exposures per train map.

This is an exposure-only diagnostic pilot. It is not a replacement for the full multi-seed matrix.

## Execution

Workflow: `.github/workflows/candidate-c-v5-3-exposure-pilot.yml`

- Contract tests and Ruff run before training.
- One 9,600-step cell runs.
- Report and checkpoint are uploaded as one artifact.
- The workflow validates execution; model quality is decided from the artifact metrics, not the workflow conclusion.

## Decision criteria

Compare the pilot directly with the matching v5.2 cell (model seed 17, data seed 20261215):
- Train sequence EM should rise materially above the v5.2 baseline of 0.78%.
- OOD sequence EM should rise materially above the v5.2 baseline of 0%.
- First/final/trailing training loss should show stable optimization rather than divergence.
- Per-encoding, query-type, and byte-length metrics must be inspected separately.
- Checkpoint reload and exact 129,600 parameter count must pass.

A positive exposure result would justify a new multi-seed, multi-data-seed v5.3 matrix. A negative result would move the investigation to staged ablations: oracle decoder-only, single-slot retrieval, multi-slot single-byte retrieval, and multi-slot multi-byte retrieval.

## Interpretation boundary

This one-cell pilot cannot establish generalization or promotion. It tests whether the v5.2 failure is substantially explained by insufficient query-example exposure.
