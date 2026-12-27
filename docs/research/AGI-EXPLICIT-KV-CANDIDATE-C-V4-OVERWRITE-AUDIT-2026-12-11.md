# Candidate C v4 repeated-key overwrite audit — 2026-12-11

## Purpose

Candidate C v4 extends explicit key-value retrieval with repeated writes to the same key. The required behavior is latest-write-wins: after a key receives multiple values, a query for that key must return the value from the final write.

This is a synthetic memory-mechanism experiment. It is not a language-model benchmark and is not evidence of general intelligence.

## Protocol implemented

- Model: `ExplicitKVOverwriteMemoryModel`, inheriting Candidate C's encoder/decoder parameterization.
- Trainable parameter budget: 129,600.
- Training fact counts: 2, 4, and 8 unique keys.
- OOD fact counts: 2, 4, 8, 16, and 32 unique keys.
- Training maps: 8 per training fact count (24 maps).
- OOD maps: 4 per OOD fact count (20 maps).
- Each map has one key selected for two additional writes; the selected key therefore occurs three times in the write stream.
- The two overwrite events are appended after all initial unique-key writes.
- Every unique key in each map is queried.
- Train/OOD map hashes are checked for disjointness.
- Ten model seeds; 1,200 optimizer steps per seed.

With these defaults, the dataset contains 112 training query examples and 248 OOD query examples per seed.

## Implementation audit

### Write semantics

The overwrite model re-encodes each incoming key and compares its normalized key vector with stored key vectors using exact tensor equality. A matching slot has its value field replaced; a new key appends a slot.

This makes latest-write-wins deterministic for repeated identical input keys. The slot-match operation is an explicit controller rule, not a learned similarity threshold. The key/query encoders and value path remain trainable, but overwrite detection itself is hard-coded equality over the encoded key.

Batched writes reject a batch in which some rows append while other rows overwrite. The current generator avoids this mixed case by placing the repeated-key updates at the same write positions in every row of a fact-count group.

### Dataset limitations

- Exactly one key is overwritten per map.
- Exactly two updates are applied to that key.
- Both updates occur at the end of the write sequence, rather than being interleaved with initial writes.
- The overwritten key is selected randomly per map, but the update schedule shape is fixed.
- The value alphabet currently contains 65 symbols. The generator samples two additional distinct overwrite values beyond the initial values, so its maximum supported unique-fact count is 63. The current v4 workflow only evaluates up to 32.

### Control naming

The inherited `shuffled_values` control cyclically rolls the value slots by one; it is a deterministic binding-corruption control, not a random permutation.

The inherited `random_read` control selects a slot using `query_token_id % slot_count`; it is a deterministic key-code-based slot baseline, not a stochastic uniform draw.

These controls are useful diagnostics, but reports must describe their exact implementation rather than overstate them as randomized controls.

## CI history and current run

- Initial v4 run `48779561105` failed at Ruff before training. Unit/contract tests had passed.
- Ruff identified import ordering in the new runner.
- The follow-up commit `77c389836a0acf2663844de2cea0087694ac76fb` fixed import ordering and formatting.
- The same fix corrected a fact-count aggregation bug: both numerator and denominator now use the unique fact count.
- Fixed v4 run `48779679555` passed the contract tests and Ruff and entered the ten-seed training step. Its model metrics and checkpoint artifact must be inspected after completion.

## Required interpretation gates

Do not promote v4 based on a green workflow alone. Inspect all ten JSON reports and checkpoints, then verify:

1. Ten seeds completed and each has 100% train exact match.
2. Every OOD map returns the latest value for the overwritten key.
3. Unmodified keys retain their original values.
4. The learned reader outperforms binding-corruption and read-ablation controls.
5. Train/OOD final-map hashes are disjoint.
6. Report accuracy by unique fact count, not by total write-event count.
7. Confirm all checkpoints load with `weights_only=True`.
8. Separate micro accuracy from map-macro accuracy and report seed dispersion.

## Next protocol after v4

A stronger v5 should vary the update schedule rather than always placing updates at the end:

- Interleave update events with initial writes at shared schedule positions across batch rows.
- Update more than one key per map.
- Vary the number of updates per selected key.
- Query both updated and untouched keys.
- Include maps with no overwrite, one overwrite, and multiple overwrites.
- Use a new dataset seed and a fresh set of model seeds.
- Keep the batch write schedule aligned, or explicitly implement and test mixed append/overwrite batches with an occupancy mask.

The key scientific question is whether the model retrieves the most recent value by matching the queried key across a variable write history, rather than exploiting the fixed tail position of the two update events.
