# G4.1 pilot audit and next experiment gate

Date: 2026-12-12

## Evidence reviewed

The B0-B3 overfit pilot (seed 17, 200 optimizer steps, batch size 4, one
answerable example per fact-count bucket) completed all four jobs successfully.
All four JSON artifacts were downloaded and inspected.

| Arm | Train joint EM | Assignment OOD | Key OOD | Format OOD | Unknown OOD |
|---|---:|---:|---:|---:|---:|
| B0 | 100% | 50% | 50% | 50% | 100% |
| B1 | 100% | 50% | 33.33% | 50% | 100% |
| B2 | 50% | 0% | 0% | 0% | 0% |
| B3 | 100% | 50% | 50% | 50% | 100% |

Each mixed OOD split contains six answerable and six unknown examples. The
50% joint scores of B0/B1/B3 therefore do not establish retrieval: their
answerable localization is zero on assignment and format OOD. B2 fails to
fit even this tiny training set. No arm is eligible for architecture fusion.

## Newly identified benchmark shortcut

The benchmark generator's `_unknown_rows` assigns the exact same absent query
key, `M9999`, to every unknown_ood example. The trainer's `add_unknown`
also uses the same fixed key for every generated unknown training/evaluation
example. Consequently, the 100% unknown accuracy in B0/B1/B3 is compatible
with learning a fixed query-token shortcut rather than learning absence
detection for arbitrary unseen keys.

The one-example-per-fact-count pilot has only six answerable training examples
and six augmented unknown examples. It is an overfit/debug gate, not a
generalization experiment.

## Metric interpretation

The runner reports joint EM, locator accuracy, value-copy EM, and unknown
accuracy. It does not report answerable-only EM, false-unknown rate on
answerable examples, or false-accept rate on unknown examples. Those metrics
must be added before the next comparison. The current copy metric is measured
from the final decoded prediction; it is not a clean copy-only oracle-locator
control.

## Next required experiment

Implement independent C0-C3 controls on answerable examples:

- C0: oracle locator + oracle copy; benchmark/data upper-bound control.
- C1: oracle locator + learned copy; isolates copy generalization.
- C2: learned locator + oracle copy; isolates locator generalization.
- C3: learned locator + learned copy; joint learned mechanism.

Also replace the fixed unknown key with per-example randomized absent keys,
ensure training and evaluation unknown-key sets are disjoint, and report
answerable-only EM, unknown accuracy, false-unknown rate, and unknown
false-accept rate. Increase training examples per fact-count bucket and add
a validation split before running the three-seed matrix.

## Decision

Keep PR #45 open as a draft. Do not run the formal B0-B3 matrix or promote
EPI-005/HIE-005/fusion until the C0-C3 controls and unknown-key audit pass.
