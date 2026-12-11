# Candidate C v5 implementation audit — 2026-12-11

## Scope

Reviewed the committed v5 generator, training runner, tests, workflow, and v5.1 protocol. This is a static implementation audit, not a result report. The ten-seed v5 Actions run must still be audited from its uploaded artifact before any measured conclusion is made.

## Current v5 run

- Workflow run: 48783768105
- Job: 149978657999
- Last refreshed state: in_progress
- Completed: dependency installation, generator/oracle tests, Ruff
- Running: ten-seed training
- Artifact: not yet listed
- Do not report v5 metrics or checkpoint validation until the artifact exists and is inspected.

## Confirmed implementation properties

1. The generator uses fixed A/U operation templates for each profile and fact count.
2. The update target plan is also profile-defined: first key, first two keys, first four keys, or a sampled key for late updates.
3. Updates are checked to occur after the target key has appeared in the write history.
4. Each map uses distinct sampled values for initial and update events.
5. The oracle applies writes in order and returns the final value for the queried key.
6. Train/OOD final-map and ordered-history hashes are checked for overlap.
7. The training runner groups rows by fact count and operation-class pattern, which keeps event positions batch-compatible.
8. Reports include updated-key and untouched-key query splits, fact count, profile, update-event count, distinct updated-key count, and per-map results.
9. The six current controls are learned, cyclically shifted values, disabled, deterministic query-code modulo-slot, first-slot-only, and no-write. There is no latest-slot control.
10. The model remains an explicit exact-key overwrite controller; the learned component does not learn a general write policy.

## Important training-objective detail

At each optimizer step, the runner computes one mean cross-entropy loss per fact-count/write-pattern group, stacks those group losses, and averages them equally.

Therefore the optimized objective is an equal-group-weighted objective, not a global query-weighted mean. Groups with fewer query rows receive the same total group weight as groups with more query rows. This may be a valid deliberate balancing choice, but it must be explicit in interpretation.

For v5.1, report both:
- equal-group-weighted loss;
- query-count-weighted global loss;
- per-group query counts and optimizer exposure;
- per-fact-count and per-operation-signature train-fit metrics.

Do not silently change the objective between v5 and v5.1 and then pool or directly compare their scores.

## Additional interpretation constraints

- The v5 OOD profiles are fixed templates, not a broad sample of legal write schedules.
- The OOD profile names are held out, but the actual tested schedule family is small and deterministic.
- The deterministic modulo-slot control must not be described as random read.
- The cyclic value rotation must not be described as a random permutation.
- The ten initialization seeds share one dataset seed; confidence intervals across seeds do not measure dataset-sampling uncertainty.
- Updated-key and untouched-key query counts differ by construction and must always be shown beside their scores.
- High performance on this byte-symbol task does not establish natural-language memory, language-model transfer, or general intelligence.

## v5.1 implementation requirements reaffirmed

1. Randomized legal topological schedules with canonical append-index/update-target signatures.
2. Separate reporting for operation-class signature overlap and full canonical signature overlap.
3. Deterministic train/OOD schedule-signature partition with zero full-signature overlap.
4. Explicit schedule legality checks and batch event-type compatibility checks.
5. A same-checkpoint latest-slot control.
6. Instrumented writer invariants: one target slot replaced, all untouched slots bitwise preserved, occupancy unchanged.
7. Equal-group and query-weighted objective metrics reported side by side.
8. One-seed smoke and full artifact preflight before the ten-seed run.

## Decision

Do not modify or restart the currently running v5 workflow. Complete its artifact audit first. Implement the v5.1 changes as a new protocol and new runner revision so the v5 result remains reproducible and comparable only within its own fixed protocol.
