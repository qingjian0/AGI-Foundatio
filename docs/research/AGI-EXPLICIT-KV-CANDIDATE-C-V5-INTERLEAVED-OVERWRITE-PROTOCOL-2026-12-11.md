# Candidate C v5 — interleaved multi-key overwrite protocol

Date: 2026-12-11
Status: protocol specification; implementation and model results not yet available.

## Research question

Does the explicit KV reader retrieve the latest value for a queried key when updates to multiple keys occur at variable positions in a write stream, including positions that are not at the end?

Candidate C v4 does not isolate this question. Every map has exactly one overwritten key, exactly two updates, and both updates occur after all initial key writes. The overwrite controller also uses exact equality between encoded key vectors. V5 keeps that controller explicit and tests whether the learned query/key/value pathway can use it across more varied histories.

This is a synthetic memory-mechanism benchmark, not a language or general-intelligence benchmark.

## Core protocol

### Per-map write history

1. Sample a set of N unique keys and one initial value per key.
2. Choose an update profile:
   - 0 updates: untouched control maps.
   - 1 update: one selected key receives one new value.
   - 2 updates: one key is updated twice, or two distinct keys are each updated once.
   - 3–4 updates: updates are distributed over one to three selected keys.
3. Place updates at varied points after the target key has first been written. Updates may occur before all initial keys have been written.
4. Query every unique key after the full write stream. Oracle target is the final value for that key.
5. Include both updated-key queries and untouched-key queries in every nonzero-update map where possible.

Use fresh values for every update event. Keep the value alphabet large enough to avoid accidental equality between the initial and replacement values.

### Batch-compatible scheduling

The current overwrite model rejects a batch when some rows append and others overwrite at the same step. Do not remove that assertion or silently pad it away.

Instead, attach a write-operation signature to each map, for example `A,A,U,A,U,A`, where `A` is a new-key append and `U` is an overwrite of an already-written key. Group map-query rows by both unique fact count and operation signature. At each time step, every row in a group therefore performs the same operation class, while the actual key being updated may differ by map.

If a later implementation supports genuinely mixed append/overwrite batches, add explicit occupancy masks and dedicated tests before using it in training.

## Train/OOD split

- Train unique-key counts: 2, 4, 8.
- OOD unique-key counts: 2, 4, 8, 16, 32; 64 only after alphabet capacity is expanded and tested.
- Train map count: at least 16 per fact-count/update-profile cell.
- OOD map count: at least 8 per fact-count/update-profile cell.
- Ten model seeds, with a new dataset seed distinct from v4.
- Keep final-map hashes disjoint and also hash the ordered write history. Final-map hashes alone are insufficient because two different histories can lead to the same final mapping.
- Hold out some update schedule signatures from training. Report results separately for seen and unseen schedule signatures.

## Required controls

Evaluate each trained checkpoint under identical OOD maps:

- learned content-addressed read;
- shuffled/cyclically corrupted values, explicitly labeled as deterministic if that is the implementation;
- disabled read;
- position-only read;
- no-write;
- deterministic query-code slot baseline, not mislabeled as random.

Add a temporal-position control that moves update events to different positions while preserving the final mapping. This detects dependence on a fixed tail location.

## Required metrics

Report both pooled micro accuracy and equal-map macro accuracy, with per-seed mean and standard deviation.

Break down learned accuracy by:

- unique fact count;
- number of update events;
- number of distinct updated keys;
- updated-key versus untouched-key queries;
- update position / schedule signature;
- seen versus held-out schedule signatures.

For each map, separately verify:
- every updated key returns its final write value;
- every untouched key returns its original value;
- no old value is returned after an overwrite.

## Correctness and promotion gates

1. Oracle validates every generated train/OOD example.
2. Unit tests cover zero, one, and multiple updates; multiple updated keys; updates before all initial keys are written; and varied schedules.
3. Batch grouping proves that each batch has a uniform append/overwrite operation at every step.
4. Train/OOD ordered-history hashes are disjoint.
5. All seeds reach 100% train exact match before OOD generalization is interpreted.
6. Learned retrieval materially exceeds all read-ablation and binding-corruption controls.
7. Updated-key and untouched-key accuracy are both reported; overall accuracy alone is insufficient.
8. All checkpoint files load with `weights_only=True`, and parameter counts match the declared budget.

## Interpretation

A positive result would support robust latest-write retrieval under varied synthetic write histories. It would not establish natural-language long-context memory, persistent memory across sessions, autonomous learning, or general intelligence.

A failure concentrated on updated-key queries would indicate that the overwrite operation or query-to-slot binding remains weak. A failure concentrated on held-out schedule signatures would indicate schedule overfitting. A large gap between updated and untouched queries would require architecture or training changes before scaling the model.

## Implementation order

1. Extend the generator and oracle with ordered write histories and schedule metadata.
2. Add batch grouping by operation signature.
3. Add tests for multiple updated keys, interleaving, and untouched-key preservation.
4. Run generator/oracle and Ruff CI before any model training.
5. Run a small one-seed smoke test and inspect all per-map outputs.
6. Run the ten-seed protocol only after the smoke test passes.
