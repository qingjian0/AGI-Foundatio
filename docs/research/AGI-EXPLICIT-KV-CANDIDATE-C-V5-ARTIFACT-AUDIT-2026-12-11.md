# Candidate C v5 Artifact Audit — 2026-12-11

## Scope and provenance

- Repository: qingjian0/AGI-Foundatio
- Workflow run: 48783768105
- Run head: 8396c1594a87de0b68b6e0d650aed5eab3493676
- Artifact ID: 16523169518
- Artifact: explicit-kv-overwrite-v5.zip
- Artifact size: 5,399,385 bytes
- SHA-256: 7a4bffe8fd3cba1ba5c9d449a022ff2b5ab9eb6b6303c81bafe529dd130b3ce4
- Artifact was downloaded and inspected, not inferred from workflow success.

## Integrity and checkpoint audit

The ZIP contains 10 per-seed JSON reports, 10 PyTorch checkpoints, and summary.json.

- Seeds: 17, 29, 43, 71, 101, 113, 127, 149, 173, 197.
- Training steps: 1,200 for every seed.
- Dataset seed: 20261214 for every seed.
- Trainable parameters: 129,600 for every seed.
- Every seed passed the 100% train exact-match gate (896/896).
- Every checkpoint loaded with torch.load(weights_only=True).
- Every checkpoint contains 6 tensors and exactly 129,600 parameter scalars.
- Each seed reports 192 train maps and 112 OOD maps.
- Train/OOD final-map hashes and write-history hashes are disjoint for every seed.
- All reported metrics checked were finite.

## OOD results

Across 10 seeds, each seed evaluated 1,472 OOD queries, for 14,720 total queries.

| Read mode | Correct / total | Pooled exact match | Mean seed exact match |
|---|---:|---:|---:|
| learned | 14,718 / 14,720 | 99.9864% | 99.9864% |
| shuffled_values (cyclic roll) | 0 / 14,720 | 0.00% | 0.00% |
| random_read (deterministic query-code modulo slot) | 1,140 / 14,720 | 7.7446% | 7.7446% |
| position_only (first slot) | 1,120 / 14,720 | 7.6087% | 7.6087% |
| disabled | 243 / 14,720 | 1.6508% | 1.6508% |
| no_write | 243 / 14,720 | 1.6508% | 1.6508% |

Learned map-macro exact match averaged 99.9944% across seeds.

### Query-type results

- Updated-key queries: 2,480 / 2,480 correct (100%).
- Untouched-key queries: 12,238 / 12,240 correct (99.9837%).
- The updated-key and untouched-key denominators are now explicit and should be retained in future comparisons.

### OOD fact-count results

| Facts | Correct / total across 10 seeds | Exact match |
|---:|---:|---:|
| 2 | 320 / 320 | 100% |
| 4 | 960 / 960 | 100% |
| 8 | 1,920 / 1,920 | 100% |
| 16 | 3,840 / 3,840 | 100% |
| 32 | 7,678 / 7,680 | 99.9740% |

### OOD update-profile results

- interleaved_double_same: 4,960 / 4,960 (100%).
- interleaved_two_keys: 4,960 / 4,960 (100%).
- interleaved_four_keys: 4,798 / 4,800 (99.9583%).

Two errors occurred in untouched-key queries at 32 facts, both in seeds 149 and 173. All updated-key queries were correct.

## Interpretation

The artifact provides strong evidence that this 129,600-parameter explicit-KV model can solve the specific v5 synthetic interleaved latest-write-wins benchmark under the fixed dataset and fixed schedule templates.

It does not establish broad schedule generalization:

1. The schedule is deterministic for each profile and fact count.
2. OOD profile names are held out, but only a small set of fixed event signatures is evaluated.
3. Updated-key selection is position-biased: interleaved_single and interleaved_double_same update keys[0]; interleaved_two_keys updates keys[:2]; interleaved_four_keys updates keys[:4].
4. The write controller uses exact tensor equality to locate an existing key slot. It is not a learned write-addressing policy.
5. The random_read control is deterministic query-code modulo slot, not stochastic random reading.
6. shuffled_values is a cyclic roll, not a random permutation.
7. No latest_slot / recency-only control is implemented. position_only reads the first slot, not the last.
8. All seeds share dataset seed 20261214. Across-seed variation is conditional on this fixed generated dataset and does not measure across-dataset uncertainty.

The v5 score must not be compared numerically with v4 as if the tasks were identical; v5 uses different update profiles and a different OOD protocol.

## Required v5.1 work

1. Generate multiple legal randomized A/U schedules per fact count and profile.
2. Randomize update target keys independently of insertion position.
3. Hold out canonical full event signatures, not merely profile labels.
4. Add latest_slot / recency-only read control.
5. Add writer invariants: overwrite exactly one existing slot; preserve all other key/value slots; occupancy unchanged; append only for unseen keys.
6. Record exposure counts and loss weighting by fact count and schedule signature.
7. Use multiple dataset seeds or independently generated dataset replicas to estimate data-generation variance.
8. Run generator/oracle tests, writer-invariant tests, latest-slot tests, lint, and one-seed smoke before the ten-seed run.

## Scientific boundary

This is a synthetic byte-symbol memory benchmark. It is not natural-language memory, general reasoning, or AGI evidence. The explicit overwrite controller is part of the task implementation and must remain visible in all claims.
