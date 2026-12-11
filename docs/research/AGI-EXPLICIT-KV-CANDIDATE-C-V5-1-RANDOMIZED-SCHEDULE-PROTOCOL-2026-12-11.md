# Candidate C v5.1 — randomized schedule generalization protocol

Date: 2026-12-11
Status: protocol design; implementation starts after v5 artifact audit.

## 1. Research question

Does Candidate C retrieve the latest value for each key when the write history contains randomized, legal, interleaved append/update events, including event signatures never observed during training?

This protocol isolates schedule generalization from the v5 fixed-template limitation. It does not change the explicit exact-key overwrite controller. Results remain scoped to a synthetic byte-symbol task.

## 2. Event representation

Represent a map history as an ordered sequence of events:

- `A(j)`: append the next not-yet-appended key, assigned canonical append index j.
- `U(j)`: overwrite the already-appended key j with a fresh value.

Canonical indices are assigned by append order, not by sampled byte identity. A schedule is legal iff:

1. Every key has exactly one initial `A(j)`.
2. Every `U(j)` occurs strictly after `A(j)`.
3. Every update event receives a fresh value distinct from every other value in that map.
4. Each query is issued after all events and targets one of the appended keys.

The operation-class signature is the A/U sequence, e.g. `A,U,A,U,A`. The full canonical schedule signature also records the target index of each update, e.g. `A0,U0,A1,U1,A2`. Keep both: operation-class signatures are used for batch grouping; full signatures are used for train/OOD schedule split and reporting.

## 3. Randomized legal schedule generation

Generate a precedence DAG for each map. Each append event is initially available. An update event U(j) becomes available only after A(j). Repeated updates to the same key must preserve their generated order.

Sample a randomized topological ordering from the currently available events using a seeded RNG. Reject and resample schedules that violate the split's structural constraints.

For interleaved OOD schedules, require at least one update before the final append event. For the multi-key OOD strata, require updates to at least two distinct keys; include a separate repeated-same-key stratum. Include one-, two-, and four-distinct-updated-key strata where fact count permits.

Avoid making every schedule a simple alternating A/U pattern. The generator should produce varied legal linear extensions, including adjacent appends, adjacent updates to different keys, and updates separated by multiple appends.

Persist per map:
- operation-class signature;
- full canonical schedule signature;
- ordered event list with canonical key index and value identity;
- update count and distinct updated-key count;
- first-update event index and normalized first-update position;
- number of appends completed at first update;
- final-map hash and ordered-history hash.

## 4. Train/OOD schedule split

Do not define OOD solely by profile name.

1. Generate a deterministic candidate pool from a dataset seed.
2. Canonicalize and deduplicate full schedule signatures.
3. Assign complete signatures to train or OOD using a deterministic hash split, stratified by fact count and update-count/distinct-key strata.
4. Assert zero intersection between train and OOD full signatures.
5. Also report operation-class signature overlap. This distinguishes unseen target-index arrangements from unseen A/U timing patterns.
6. Keep final-map hashes and ordered-history hashes disjoint across splits.
7. Report the number of unique signatures, maps per signature, and examples per signature in each split.

For fact counts 2/4/8, reserve a substantial fraction of legal signatures for OOD. For extrapolation counts 16/32, report separately: these combine schedule novelty with larger memory occupancy and must not be pooled as pure schedule-generalization results.

## 5. Batch construction

The current writer rejects a batch that mixes append and overwrite behavior at one event index. Preserve that invariant.

Group query rows by:
- unique fact count;
- operation-class signature;
- event position.

Rows may have different full canonical signatures and different update target indices, provided every row performs the same operation class at each event index. Before training, assert the batch event-type vector is identical for all rows.

Do not pad histories with fake writes. If future code supports mixed operation classes through explicit masks, treat it as a separate implementation with dedicated occupancy and gradient tests.

## 6. Required controls

Evaluate every control on exactly the same held-out examples and the same trained checkpoint:

- learned content-addressed read;
- `latest_slot`: select the last occupied slot;
- first-slot-only read;
- deterministic query-code modulo-slot read (never label it random);
- cyclically shifted value bank (never label it random shuffle);
- disabled read;
- no-write.

The `latest_slot` control is essential. It measures whether the query can be ignored and the model can exploit recency alone.

## 7. Writer invariants

For each update event, instrument and test:

1. Exactly one existing slot matches the encoded key.
2. The matched slot index is the intended canonical key's slot.
3. Only the value field in that slot changes.
4. Every other key and value field is bitwise unchanged.
5. Memory occupancy is unchanged.
6. An update never appends a new slot.
7. Duplicate key encodings are rejected or explicitly surfaced; they must not silently overwrite multiple slots.

For each append event, assert occupancy increases by exactly one and all prior slots remain unchanged.

## 8. Metrics and statistical reporting

Report per seed and aggregated across seeds:
- OOD pooled micro exact match;
- equal-map macro exact match;
- per-map score distribution;
- per-fact-count and per-profile scores;
- updated-key and untouched-key scores with correct denominators;
- per-update-event-count and per-distinct-updated-key-count scores;
- per-operation-class and per-full-schedule-signature scores;
- seen/unseen signature counts and performance;
- first-update position buckets;
- all control scores on identical examples.

Provide mean, standard deviation, and confidence interval across initialization seeds. If all seeds share one dataset seed, explicitly state that these intervals quantify initialization/training-seed variation on one fixed dataset, not dataset-sampling uncertainty.

Never compare v5.1 scores directly with v5/v4 as if the task distribution were unchanged.

## 9. Promotion gates

A v5.1 run is interpretable only if:

1. Generator, oracle, and schedule legality tests pass.
2. Train/OOD full schedule signatures are disjoint.
3. Final-map and ordered-history hashes are disjoint.
4. Every seed passes the predeclared 100% train exact-match gate.
5. Every update passes all writer invariants.
6. Updated-key and untouched-key denominators are nonzero and reported.
7. Learned retrieval materially exceeds `latest_slot` and the other controls.
8. Performance is reported separately for seen and unseen operation-class signatures and full signatures.
9. All reports and checkpoints are independently inspected; checkpoints load with `weights_only=True` and match the 129,600-parameter budget.

If the learned reader does not beat `latest_slot`, do not claim query-conditioned associative retrieval. If it beats `latest_slot` but fails unseen full signatures, report schedule overfitting rather than generalization.

## 10. Implementation order

1. Finish and audit the current v5 ten-seed artifact.
2. Add canonical event and schedule-signature data structures.
3. Add randomized legal topological-order generator and deterministic split.
4. Add schedule legality, split disjointness, and batch compatibility tests.
5. Add `latest_slot` control and writer-invariant instrumentation.
6. Run generator/oracle tests, Ruff, and one-seed smoke.
7. Inspect smoke reports and per-map event traces.
8. Launch the ten-seed run only after all preflight gates pass.

## 11. Interpretation boundary

A positive result supports query-conditioned latest-value retrieval across held-out synthetic write schedules. It does not establish natural-language memory, long-context language understanding, persistent cross-session memory, autonomous learning, or general intelligence.
