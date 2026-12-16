# HIE-005 Retrieval V2 Pilot Postmortem — 2026-12-16

## Run provenance

- Repository: `qingjian0/AGI-Foundatio`
- Pull request: #46, branch `research/top30-unified-research-v01`
- Head: `2819195bad9e2c1f81c59885cef22bc49c39e75d`
- GitHub Actions run: `49747232663` — completed successfully
- Artifact: `top30-retrieval-v2-HIE-005` (artifact ID `16979700321`)
- Protocol: seeds 17/29/43; 400 updates per seed; batch 16; AdamW; learning rate 0.001; 288 unique training examples per seed; 6,400 sampled presentations per seed.
- Aggregation: hierarchical bootstrap, 2,000 replicates.

## Results

| OOD split | Raw EM | Gated EM | Answerable EM | Unknown EM | Balanced accuracy | Byte accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Assignment remapping | 19.21% | 35.76% | 0.69% | 37.73% | 48.96% | 23.62% |
| Unseen numeric key ID | 25.46% | 39.70% | 0.00% | 50.93% | 48.50% | 31.54% |
| Unseen key prefix | 29.98% | 40.86% | 0.23% | 59.72% | 50.35% | 32.80% |
| Unseen value vocabulary | 24.19% | 35.76% | 0.00% | 48.38% | 49.88% | 30.37% |
| Alternate serialization | 21.41% | 36.81% | 0.00% | 42.82% | 49.88% | 25.84% |

The always-UNKNOWN control scored exactly 50.00% exact match on every balanced OOD split for all three seeds. HIE-005's raw and threshold-gated exact match remained below that trivial control on every split.

## Training and calibration observations

- Training loss fell from 5.48–5.76 to 0.29–0.35.
- Each seed sampled 6,400 presentations from 288 unique examples: 22.22 presentations per unique example on average.
- The selected validation thresholds were 1.4451, 1.3375, and -1.9634 for seeds 17, 29, and 43.
- Validation balanced accuracy was only 51.04%, 51.74%, and 50.35%, respectively.
- The threshold direction differed sharply for seed 43, which also showed large false-accept / false-unknown swings across OOD splits.

The loss decrease therefore demonstrates optimization on the tiny synthetic training set, not successful retrieval generalization. The answerable exact-match rate is effectively zero across the OOD suite; balanced accuracy is approximately chance.

## Decision

**HIE-005 does not pass the current synthetic retrieval promotion gate.** Keep it as the historical hierarchical-memory reference; do not promote it and do not infer that the architecture is universally invalid. The evidence rejects this particular trained configuration on this benchmark.

Do not start the 2B-token foundation pretraining based on this result. Continue with the already-defined paired comparison against EPI-005 and TRA-010. After that comparison, expand the seed count and diagnose the retrieval mechanism before any architecture promotion.

## Evaluation/reporting correction

The original Markdown aggregate table emitted ten metric cells but declared only nine metric columns: `byte_accuracy` had no header, shifting the displayed AUROC/AUPRC labels. The renderer header and regression test are corrected in the follow-up commit. The underlying JSON metrics were correctly named; this was a Markdown presentation defect, not a score-calculation defect.

## Scope

This is a synthetic key-value retrieval diagnostic. It does not measure Chinese or English language modeling, code generation, mathematics, or general AGI capability.


## Independent repeat run and reproducibility finding

A second completed run on the same commit `d90ec85ebabcdad9cc1a5fca79774b894c39fa13` was collected through PR-triggered Actions run `49757072175` (artifact `16980353640`). It used the same seeds, protocol, and per-seed dataset manifest hashes as the first run `49747232663` (artifact `16979700321`).

The second run independently confirms the failed retrieval result, while exposing a reproducibility issue:

| Seed | First-run final loss | Repeat final loss | First threshold | Repeat threshold |
|---:|---:|---:|---:|---:|
| 17 | 0.3479 | 0.3539 | +1.4451 | -2.3546 |
| 29 | 0.2888 | 0.2966 | +1.3375 | +1.4420 |
| 43 | 0.3111 | 0.3111 | -1.9634 | -1.9634 |

The dataset SHA-256 manifests match exactly across the two runs for each seed. Nevertheless, seed 17's selected threshold changes sign and seed 29's threshold shifts, with corresponding changes in the OOD metrics. This means the current run is not yet demonstrated to be bitwise/reliably reproducible from the recorded seed alone. The cause has not yet been isolated; do not attribute it to a specific kernel or random source without a controlled replay.

The repeat run's answerable exact match was 0.00–0.46% across the five OOD splits, and balanced accuracy remained 49.31–50.46%. The repeat therefore does not change the no-promotion decision. It does strengthen the case for adding an explicit deterministic replay check before interpreting small candidate deltas.

### Repeat-run metric snapshot

| OOD split | Raw EM | Answerable EM | Balanced accuracy |
|---|---:|---:|---:|
| Assignment remapping | 19.79% | 0.46% | 49.77% |
| Unseen numeric key ID | 25.12% | 0.23% | 49.31% |
| Unseen key prefix | 30.21% | 0.00% | 50.46% |
| Unseen value vocabulary | 25.23% | 0.00% | 49.77% |
| Alternate serialization | 21.99% | 0.46% | 50.46% |

This is a second independent run, not an aggregate pooling of both runs. Keep both artifacts as separate provenance records.

## Latest replay and source-diff audit (2026-12-16)

A third completed HIE-005 run was collected on head `5a97b3a9de5694de5387800dbda20f2814d09aa0`:

- Actions run: `49766068611` (completed successfully).
- Artifact: `top30-retrieval-v2-HIE-005`, artifact ID `16984712108`.
- Seeds and training protocol are unchanged: 17/29/43, 400 updates, batch 16, AdamW, learning rate 0.001.
- Its per-seed manifest hashes, final losses, selected thresholds, and complete evaluation records match the prior repeat artifact `16980353640` exactly.

The latest run therefore reproduces the second run, rather than introducing a third distinct outcome. The latest aggregate remains a failed model-promotion result: answerable EM is 0.00–0.46% across the five OOD splits, and balanced accuracy is 49.31–50.46%. The aggregate report's status `PASS` means the aggregation workflow completed its contract; it does not mean HIE-005 passed the model-quality gate.

A Git commit comparison narrows the unresolved discrepancy:

- `2819195bad9e2c1f81c59885cef22bc49c39e75d` → `d90ec85ebabcdad9cc1a5fca79774b894c39fa13`: only this postmortem and the Markdown aggregate header/test changed. No training runner, dataset, or architecture implementation changed.
- `d90ec85ebabcdad9cc1a5fca79774b894c39fa13` → `5a97b3a9de5694de5387800dbda20f2814d09aa0`: only this report and the implementation-census workflow concurrency key changed. No training runner, dataset, or architecture implementation changed.

Thus the first-versus-second training divergence is not explained by a source-code change in the training path. The current workflow installs an unpinned CPU PyTorch package and does not record the exact Python/PyTorch versions, runner image, deterministic-algorithm setting, or initial model-state digest. These are reproducibility audit gaps, not proven causes of the divergence.

### Required deterministic replay instrumentation

Before interpreting small architecture deltas, the runner should record for every seed:

1. Python, PyTorch, platform, CPU, and GitHub runner image/version.
2. Deterministic-algorithm and backend settings; enable deterministic algorithms where supported and fail on unsupported nondeterministic operations.
3. SHA-256 of the initialized model state immediately before training, plus a digest of the sampled training-example IDs for every step or a reproducible sampler-state trace.
4. A compact training trace digest over step losses and final model-state tensors.
5. Exact dependency lock/version metadata in the uploaded artifact.

Then run the same candidate/seed twice on the same pinned environment. Compare initial-state digests first, then per-step batch IDs, loss trace, final weights, validation margins, and threshold. This separates initialization, sampling, optimization, and evaluation drift. Until this gate passes, keep architecture ranking decisions provisional.

### Environment-log cross-check

The workflow job logs for the first run `49747232663` and second run `49757072175` were inspected after the source-diff audit. Both report the same visible software environment:

- GitHub runner version: `2.338.2`.
- Runner image: `ubuntu-26.04`, image release `ubuntu26/20261129.15`.
- CPython: `3.11.18`.
- PyTorch: `2.15.0+cpu`.

Therefore, although the workflow currently installs PyTorch without an exact version pin, **PyTorch-version drift is not supported as the explanation for these two observed runs**: both logs show the same resolved version and runner image. The physical CPU model/features and numerical backend details were not recorded, and the run artifacts do not contain per-step batch IDs, loss traces, or initial/final state digests. The source and visible environment comparisons have narrowed the unexplained difference, but have not identified its cause.

The next controlled replay must capture CPU model/features and backend configuration, enable deterministic-algorithm enforcement, and record initial-state, sampler, loss-trace, and final-state digests. If two replays still diverge under an identical captured environment, bisect the training trace to the first differing step before changing the model or benchmark.


## Fourth completed run: replay still diverges (2026-12-16)

A fourth HIE-005 run was collected from PR workflow run `49776631560` on head `b5632ee7ce96c168618fce16561a6d804623c3e9` (artifact `16994750642`). The run completed successfully as a workflow, but this is not a model-quality pass.

The fourth run reuses the same per-seed dataset manifests as the earlier runs:
- seed 17: `325338f6e4f4f932ebffb44a76c4dd455a3b204d9c2b1e5c04dd728977d84e77`
- seed 29: `89e18cfa7a8eeba33356cd0ae5f397a6ebe376a82df333b24917dc4ed09fa8e0`
- seed 43: `24b67569226f6b1b197dfaaa368d2ffd7c90eb19326a50f7f92b4323c8dbed3f`

### Seed-level replay comparison

| Seed | Second-run final loss | Fourth-run final loss | Second-run threshold | Fourth-run threshold |
|---:|---:|---:|---:|---:|
| 17 | 0.3538724 | 0.3478810 | -2.3545854 | +1.4451449 |
| 29 | 0.2966255 | 0.2966255 | +1.4419880 | +1.4419894 |
| 43 | 0.3111131 | 0.2901252 | -1.9634054 | +5.3312201 |

Seed 29 is effectively identical across these two runs. Seeds 17 and 43 diverge despite matching manifests. Seed 43's threshold moves by more than seven logit-margin units, while its final loss also changes.

### Fourth-run aggregate snapshot

| OOD split | Raw EM | Answerable EM | Balanced accuracy | Gated EM |
|---|---:|---:|---:|---:|
| Assignment remapping | 19.10% | 0.69% | 49.42% | 48.96% |
| Unseen numeric key ID | 24.88% | 0.00% | 48.50% | 45.95% |
| Unseen key prefix | 29.75% | 0.23% | 50.00% | 49.77% |
| Unseen value vocabulary | 23.73% | 0.00% | 50.00% | 49.31% |
| Alternate serialization | 20.72% | 0.00% | 49.88% | 49.88% |

The benchmark's answerable exact-match metric remains effectively zero. The workflow's `status: PASS` indicates that the aggregation contract completed; it does not indicate retrieval capability or promotion eligibility.

### Updated diagnosis and next gate

The earlier statement that the third run matched the second run is not a stable conclusion across subsequent reruns. The fourth run demonstrates seed-dependent replay divergence again. Dataset generation is stable at the manifest level, but that alone does not establish identical optimizer batches, initialization, training trajectory, or evaluation state.

The next implementation increment must instrument the actual training path rather than add more reruns:
1. Record Python/PyTorch versions, OS image, CPU model/features, thread settings, and deterministic backend flags in each seed report.
2. Record an initial model-state SHA-256 immediately after candidate instantiation and before optimizer updates.
3. Record the exact sampled example IDs (or a per-step sampler digest) for all 400 updates.
4. Record a per-step loss trace digest and final model-state SHA-256.
5. Record validation answerability margins and the selected threshold inputs, so calibration drift can be separated from training drift.
6. Add a same-seed replay test that compares these stage digests and reports the first divergent stage.

Do not widen the architecture leaderboard or promote HIE-005 until replay stability is demonstrated. Keep the paired HIE-005/EPI-005/TRA-010 comparison as a separate, still-untriggered experiment; its workflow must not be conflated with this HIE-005-only pilot.
