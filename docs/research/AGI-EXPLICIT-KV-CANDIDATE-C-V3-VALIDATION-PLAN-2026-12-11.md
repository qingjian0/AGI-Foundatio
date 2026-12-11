# Candidate C v3 Validation Plan — 2026-12-11

## Current verified baseline

The research branch baseline at plan creation was `87ff908f1ac5d706940aba5b82e4e4a3b1127484`; the active branch has since advanced.

Candidate C v2 workflow [48769644815](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48769644815) completed successfully and uploaded artifact [16517030033](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48769644815/artifacts/16517030033). The committed research record reports five seeds (17, 29, 43, 71, 101), 1,200 steps, exactly 129,600 trainable parameters, and 5/5 train-fit gates.

Reported OOD exact match on the same trained checkpoints:
- learned content-addressed read: 94.50%; map-macro 94.84%;
- shuffled values: 0.17%; map-macro 0.63%;
- random slot: 13.33%;
- position-only: 12.50%;
- disabled read and no-write: 3.67% each.

OOD fact-count scores for learned read were 95.00%, 96.25%, 93.75%, and 94.38% at 2, 4, 8, and 16 facts. This is strong synthetic key/value binding evidence, not natural-language or general-intelligence evidence.

## Next experiment: Candidate C v3

Purpose: test whether v2 survives fresh map generation, ten seeds, and 32-fact capacity.

### Dataset

- New dataset seed: 20261212.
- Train fact counts: 2, 4, 8.
- Train maps per count: 8.
- OOD fact counts: 2, 4, 8, 16, 32. The key alphabet is expanded to 32 unique symbols so the 32-fact map is constructible.
- OOD maps per count: 4.
- Every map is queried once per key.
- Train/OOD map hashes must be disjoint.
- Use deterministic printable one-byte ASCII alphabets with at least 64 distinct symbols per role; exclude `<` and `>` so prompt delimiters remain unambiguous. Record the exact alphabets in every run manifest. The previous alphabets had fewer than 32 symbols, so the old 32-fact target was not executable without this expansion. A multi-byte encoding is unnecessary for 32/64 unique symbols under the current byte-level model; reserve multi-byte IDs for capacities beyond the available safe one-byte alphabet.

### Training

- Seeds: 17, 29, 43, 71, 101, 113, 127, 149, 173, 197.
- 1,200 optimizer steps per seed.
- Learning rate 0.001.
- Exactly 129,600 trainable parameters.
- CPU execution, identical optimizer and update schedule across seeds.

### Same-checkpoint inference controls

Evaluate each trained checkpoint with:
1. learned content-addressed read;
2. shuffled value bank;
3. random slot read;
4. position-only read;
5. disabled read;
6. no-write.

All controls must use the exact same checkpoint, maps, queries, and targets. This avoids the training-condition confound from the first pilot.

### Acceptance gates

- 10/10 training-fit gates at 100% exact match.
- Learned read at least 90% OOD exact on 2/4/8/16 facts.
- Report 32-fact performance separately; do not pool it with in-range sizes.
- Shuffled-value accuracy must fall near the within-map chance baseline.
- Learned read must exceed random, position-only, disabled, and no-write controls on map-macro accuracy.
- Report per-seed and per-map scores, not only pooled query accuracy.
- Verify artifact SHA-256, JSON schema, checkpoint load, parameter count, and seed/dataset manifests.

If any train-fit gate fails, treat the corresponding OOD score as diagnostic only. If 32-fact performance drops, report capacity saturation rather than extrapolating from the 16-fact result.

## Follow-up after v3

1. Rotate or permute key/value alphabets and evaluate unseen symbol assignments.
2. Add distractor facts and variable query positions.
3. Add overwrite semantics: write K->V1, then K->V2, and verify latest-write behavior.
4. Add continual writes and multiple alternating queries.
5. Adapt Candidate A and B to the exact same explicit-KV task interface for a fair architecture comparison.
6. Keep natural-language prompts as a separate later stage.

## Decision rule

Candidate C remains the leading associative-memory candidate based on v2. It is not declared a final winner until v3 replication, symbol-rotation, overwrite, and matched A/B tests are complete. The 97.6M decoder-only language-model track remains independent; synthetic KV success does not substitute for next-token training or corpus release gates.


## v3 implementation update

- Expanded the unique key alphabet to 32 symbols; the previous alphabet had only 31 and could not construct a 32-fact map.
- Added an explicit 32-fact OOD generator/oracle regression test.
- Updated the Candidate C workflow to run ten seeds (17, 29, 43, 71, 101, 113, 127, 149, 173, 197), dataset seed 20261212, and OOD fact counts 2/4/8/16/32.
- Runner manifests now record dataset seed, key/value alphabets, and train/OOD map hashes. Artifact output is versioned as `explicit-kv-candidate-c-v3`.
- This commit starts the v3 workflow through the existing push trigger. Results remain pending until Actions completes and the artifact is independently inspected.


## Implementation correction — 2026-12-11

The original v3 plan's 32-fact requirement conflicted with the v2 key/value alphabets, which each contained fewer than 32 symbols. The v3 implementation expands both roles to at least 64 distinct printable ASCII bytes, excludes the prompt delimiters `<` and `>`, and records the alphabets and dataset seed in each run report. This keeps the existing byte-level model interface intact while enabling 32/64-fact protocol validation. It does not claim support for arbitrary multi-byte values.

The v3 workflow is separate from the v2 workflow and runs ten seeds on the 2/4/8 train maps with OOD fact counts 2/4/8/16/32. A separate contract test validates 64-fact map generation and oracle coverage; 64-fact model training is not part of this v3 run.


## Candidate C v3 expanded-alphabet results — 2026-12-11

Workflow [48776847359](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48776847359) completed successfully and uploaded artifact [16519167791](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48776847359/artifacts/16519167791). The archive was downloaded and independently inspected.

- ZIP SHA-256: `5c1bb50c444fe521e7b91a92656f9edd9a51adc5d084966d653065cd89a107ed`.
- Protocol: `explicit-kv-candidate-c-v3`; dataset seed 20261212.
- Ten initialization seeds: 17, 29, 43, 71, 101, 113, 127, 149, 173, 197.
- 1,200 steps per seed; learning rate 0.001; 129,600 trainable parameters.
- Key and value alphabets: 65 printable ASCII symbols each; `<` and `>` excluded.
- Train: 2/4/8 facts, 8 maps per count, 24 maps and 112 queries per seed.
- OOD: 2/4/8/16/32 facts, 4 maps per count, 20 maps and 248 queries per seed.
- Train-fit gate: 10/10 seeds at 100% exact match.
- All ten checkpoints loaded with `torch.load(weights_only=True)`; every checkpoint had exactly 129,600 trainable scalars.

### Same-checkpoint OOD controls

| Read mode | OOD exact | Map-macro exact |
|---|---:|---:|
| Learned content-addressed read | 57.30% | 65.75% |
| Shuffled values | 0.40% | 0.67% |
| Random slot | 7.66% | 17.81% |
| Position-only | 6.41% | 13.97% |
| Disabled | 1.69% | 1.59% |
| No-write | 1.69% | 1.59% |

Learned-read exact by OOD fact count:
- 2 facts: 65.00%
- 4 facts: 88.75%
- 8 facts: 62.50%
- 16 facts: 64.53%
- 32 facts: 47.97%

Across seeds, learned OOD exact mean was 57.30%, standard deviation 6.62 percentage points, and range 48.79–66.53%. At 32 facts, per-seed learned exact ranged 35.16–59.38%.

### Comparison with the 32-symbol v3 pilot

Earlier v3 artifact [16519042450](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48776258385/artifacts/16519042450), ZIP SHA-256 `49a21822e08c47dad5171e45d205a8e15897b1aec4f496e07f1a347b104054a4`, used a 32-symbol alphabet with the same ten initialization seeds, dataset seed, optimizer schedule, and fact-count split. It scored 85.65% pooled OOD exact, 90.27% map-macro, and 80.23% at 32 facts.

Expanding the alphabet from 32 to 65 symbols reduced pooled OOD exact by 28.35 points and 32-fact exact by 32.26 points. This is a clear symbol-space generalization gap. The expanded run still shows binding sensitivity: shuffled-value accuracy is 0.40%, while learned read is 57.30%. Do not report the earlier 32-symbol score as representative of the expanded symbol space.

### Interpretation and next gates

Candidate C retains a strong binding-sensitive retrieval signal at 65 symbols, but it does not meet the original 90% OOD gate under the expanded alphabet. The 32-fact result is well above its 3.125% within-map chance baseline, yet it shows substantial capacity/generalization degradation. Next tests: paired symbol-frequency controls, alphabet rotation with held-out symbol subsets, distractors, repeated-key overwrite, and multiple alternating queries. A/B matched baselines remain outstanding. 64-fact map generation/oracle coverage is unit-tested; 64-fact model training has not been run.
