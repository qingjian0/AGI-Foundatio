# Candidate C v5 audit and v5.1 research gaps

Date: 2026-12-11

## Current v5 implementation

The v5 generator creates latest-write-wins key/value histories and separates final-map hashes from ordered-history hashes. Train profiles are `none`, `late_single`, `interleaved_single`, and `late_double_same`. Held-out profiles are `interleaved_double_same`, `interleaved_two_keys`, and `interleaved_four_keys`. The current pilot uses 2/4/8 unique facts for training and 2/4/8/16/32 for OOD, with 10 seeds and 1,200 optimizer steps per seed.

The runner reports exact match and map-macro exact match, split by query type, fact count, update profile, update-event count, and number of distinct updated keys. It records final-map and ordered-history hashes and saves per-seed checkpoints and JSON reports.

## Important interpretation limits

1. **Update schedules are currently fixed per profile and fact count.** Keys and values vary, but a profile's A/U operation sequence does not vary across maps. Therefore the current OOD result tests a small set of held-out schedule signatures, not broad schedule generalization.
2. **Overwrite detection is an explicit controller rule.** The memory writer checks exact equality of encoded key tensors and replaces the matching slot. This is not a learned similarity-based write-addressing policy. The experiment evaluates learned key/query/value representations under a hand-coded latest-write-wins controller.
3. **The current control set lacks a last-slot/recency-only baseline.** `position_only` selects slot zero; `random_read` is actually a deterministic query-code modulo-slot baseline; `shuffled_values` is a cyclic value roll. These names must not be interpreted as randomized controls.
4. **The benchmark is synthetic and byte-symbol based.** Even strong performance is not evidence of natural-language memory, general reasoning, or AGI.
5. **The CPU Actions run is a pilot.** No GPU throughput or production training conclusion follows from it.

## Required v5 result audit

Before interpreting the pilot, inspect all ten reports and checkpoints. Verify:

- exactly ten reports and ten checkpoints;
- every checkpoint loads with `torch.load(..., weights_only=True)`;
- every model has exactly 129,600 trainable parameters;
- all ten training exact-match scores meet the predeclared fit gate;
- train/OOD final-map hashes and ordered-history hashes are disjoint;
- updated-key and untouched-key metrics are both reported with nonzero denominators;
- OOD performance is reported per fact count and update profile;
- inference controls use the same learned checkpoint;
- no missing, non-finite, or inconsistent aggregate values.

Do not compare v5 scores directly with v4/v3 scores as if they were the same task: v5 changes update schedules and query coverage.

## v5.1 priorities

1. Sample multiple legal A/U schedules per profile and fact count. Generate schedules by randomized topological ordering subject to each update occurring after its target key's first append.
2. Require interleaved OOD histories to contain at least one update before all initial keys have been appended.
3. Hold out schedule signatures, not only profile names; report seen/unseen signature counts and per-signature performance.
4. Add a `latest_slot` or `recency_only` read control that always selects the last occupied slot. Keep the existing deterministic query-code baseline named accurately in reports.
5. Add an explicit overwrite-controller audit: verify that every update replaces exactly one existing slot, preserves all untouched slots, and never increases memory occupancy.
6. Increase OOD map counts and schedule diversity only after the ten-seed v5 artifact is audited.

## Current status

The ten-seed v5 Actions job is in progress. Generator/oracle tests and Ruff completed successfully. No v5 result metrics or checkpoints are available until the workflow and artifact inspection complete.
