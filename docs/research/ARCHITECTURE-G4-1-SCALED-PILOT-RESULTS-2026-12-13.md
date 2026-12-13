# G4.1 Scaled Pilot Results — 2026-12-13

## Provenance

- Pull request: [#45](https://github.com/qingjian0/AGI-Foundatio/pull/45)
- Experiment commit: `2173176e8adffc15330bae208ad0f822c4dda146`
- Scaled pilot run: [48989345127](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48989345127)
- Split audit run: [48989345138](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48989345138)
- Protocol: B0/B1/B2/B3, seeds 17 and 29, 400 optimizer steps, batch size 4, four answerable examples per fact-count bucket, six fact-count buckets (4/8/12/16/24/32), 24 answerable plus 24 unknown training examples per seed.
- Candidate under test: EPI-005; 133,152 base parameters and 23,282 auxiliary parameters for B1/B2/B3.

This is a synthetic retrieval-mechanism ablation, not a language capability or AGI benchmark.

## Data-integrity audit

The generated audit artifact reports schema `retrieval-stress-audit-v06` and status `PASS`.

- Train Unknown keys vs Assignment OOD: 0 overlap.
- Train Unknown keys vs Key OOD: 0 overlap.
- Train Unknown keys vs Format OOD: 0 overlap.
- Train Unknown keys vs Unknown OOD: 0 overlap.
- Assignment/Format/Unknown evaluation views share the same 24 absent keys for their paired underlying examples. This is intentional.
- Each split has 24 unique absent-query keys, all absent from that row's facts, with the same key shape and namespace as answerable keys.

This closes the train/test Unknown-key contamination found by the earlier v0.5 audit.

## Answerable retrieval results

The table reports answerable-only exact match (24 answerable examples per split), excluding the Unknown half of each mixed split.

| Arm | Seed | Assignment OOD | Key OOD | Format OOD |
|---|---:|---:|---:|---:|
| B0 autoregressive | 17 | 0.0% | 4.2% | 0.0% |
| B0 autoregressive | 29 | 0.0% | 0.0% | 0.0% |
| B1 locator + autoregressive copy | 17 | 4.2% | 4.2% | 4.2% |
| B1 locator + autoregressive copy | 29 | 0.0% | 0.0% | 0.0% |
| B2 locator + pointer copy | 17 | 0.0% | 4.2% | 0.0% |
| B2 locator + pointer copy | 29 | 0.0% | 4.2% | 0.0% |
| B3 locator + pointer copy + unknown route | 17 | 0.0% | 0.0% | 0.0% |
| B3 locator + pointer copy + unknown route | 29 | 0.0% | 0.0% | 0.0% |

No arm demonstrated reliable answerable OOD retrieval. The highest observed cell is 1/24 (4.2%), and it is not consistent across seeds or splits.

## Unknown detection

Unknown-only accuracy on the held-out Unknown OOD set (24 examples):

| Arm | Seed 17 | Seed 29 |
|---|---:|---:|
| B0 | 33.3% | 45.8% |
| B1 | 29.2% | 45.8% |
| B2 | 0.0% | 0.0% |
| B3 | 25.0% | 29.2% |

The previous fixed-key and cross-split leakage shortcuts are removed, but unknown detection is still poor. Mixed-split joint EM must not be used as a retrieval score.

## Cross-controls

C0 (oracle locator + oracle copy) is 100% on every non-empty answerable split for both B2 and B3 at both seeds. The data/label contract is therefore internally consistent.

The learned components remain weak:
- C1 (oracle locator + learned copy) ranges from 0% to 8.3% on these answerable OOD splits.
- C2 (learned locator + oracle copy) ranges from 0% to 25%.
- C3 (learned locator + learned copy) is 0% in nearly all cases; the few non-zero cells are at most 4.2%.

This isolates failures in both learned localization and learned copying, with the locator also limiting the combined mechanism.

## Interpretation and gate

1. The v0.6 split audit passes its train-vs-OOD absent-key isolation checks.
2. The symbolic/oracle control C0 passes at 100%.
3. B0-B3 do not pass the retrieval generalization gate. Higher training EM, especially B2's 100% answerable training EM, is memorization under this protocol rather than transferable retrieval.
4. Do not start a formal three-seed architecture matrix, change candidate rankings, fuse these mechanisms into a promoted architecture, or advance to G5 on this evidence.
5. The next research step is a mechanism redesign, not simply more training steps: establish a deterministic fact/key-to-span supervision path and independently test learned locator and learned value-copy heads with a controlled memorization/generalization split. Preserve B0-B3 as negative baselines.

## Follow-up validation fixes

The first CI pass on the same PR head exposed two execution/test defects:
- Direct CLI execution of `scripts/architecture_retrieval_stress_v03.py` could not import the repository's `scripts` package.
- A smoke test extracted the literal `unknown` suffix instead of the four-digit sample serial when comparing paired absent keys.

Follow-up fixes were committed:
- `3794ead03b0cef6db8977b33a19544d68d176e58` — add repository root to the benchmark script's import path.
- `986c80eb5653dc4989717cf2d4904a09c5acadbc` — correct paired sample-serial extraction in the smoke test.

These follow-up commits do not change the neural training/evaluation algorithm or the pilot metrics above. Their CI reruns are tracked separately. PR #45 remains an open draft.
