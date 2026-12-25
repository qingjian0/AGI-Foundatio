# Candidate C v5.2 research plan: multi-byte value retrieval

Date: 2026-12-11

## Why v5.2 is required

v5.1 passes 9/9 model-dataset cells at 100% exact match with the exact 129,600-parameter budget. However, its benchmark uses one-byte keys and one-byte values, and the current decoder emits exactly one byte per read. The result validates content-addressed retrieval for a narrow symbolic key/value task; it does not validate copying strings or UTF-8 payloads.

v5.2 isolates the next capability: **retrieve and decode a variable-length value sequence from an explicitly addressed memory slot**.

## Scope

Keep the v5.1 memory controller and schedule protocol as the baseline:
- exact-key overwrite controller remains unchanged in the first v5.2 experiment;
- learned query/key content addressing remains the retrieval mechanism;
- memory capacity remains 32 unique facts;
- exact parameter budget remains 129,600;
- semantic paraphrase and learned write-addressing are separate later experiments.

## Model change

Replace the one-step byte decoder with a tied-weight autoregressive byte decoder that reuses the existing embedding and recurrent matrix:

1. Retrieve the value vector using the learned query/key attention.
2. Initialize decoder hidden state with the existing value decoder projection.
3. Predict the next byte from the tied 256-byte embedding table.
4. Feed the teacher-forced previous target byte through the shared recurrent update during training.
5. Continue until a reserved EOS byte or the 16-byte decode ceiling.

Reserve byte 0 as EOS for this synthetic protocol. Generated UTF-8 text cannot contain a zero byte, so valid payload bytes remain unambiguous. The decoder must learn EOS placement; do not provide target lengths as inference inputs.

No new trainable parameters are required if the existing tied embedding, recurrent matrix, and value projection are reused. The exact parameter audit must still run after the architecture change.

## Data design

### Keys

- ASCII keys: 2–12 bytes, variable length.
- UTF-8 keys: 2–12 bytes, including multi-byte code points.
- Keys are unique within a map.
- OOD uses new key strings and new key/value combinations, not merely a permutation of a fixed one-byte alphabet.

### Values

- ASCII values: 2–16 bytes.
- UTF-8 values: 2–16 bytes, including CJK and mixed-script strings.
- Values are sampled without replacement within a map.
- The same value may occur in another map.
- No null bytes are allowed because byte 0 is reserved for EOS.

### Histories

Retain the v5.1 profiles:
- no overwrite;
- late single-key overwrite;
- interleaved single-key overwrite;
- late double update to the same key;
- held-out interleaved double update to the same key;
- held-out interleaved updates to two distinct keys;
- held-out interleaved updates to four distinct keys.

Generate structural schedules before generating payload bytes. Keep train/OOD final-map hashes, ordered-history hashes, and structural schedule signatures disjoint.

## Training objective

- Key/query retrieval objective remains the v5.1 content-addressed read objective.
- Value decoding uses masked byte-level cross-entropy over payload bytes plus EOS.
- Padding positions after EOS do not contribute to loss.
- The primary retrieval loss is query-count weighted.
- Report group-balanced loss separately.
- Record exposure counts by value-length bucket, key-length bucket, update profile, and schedule signature.

Do not pass target value length, target byte count, or EOS position to inference.

## Controls

Run every control from the same trained checkpoint and on the same OOD examples:
- learned content-addressed read + autoregressive decoder;
- per-map shuffled value slots;
- first occupied slot;
- latest occupied slot;
- query-code modulo slot;
- disabled memory;
- no-write memory;
- symbolic exact-lookup oracle.

The symbolic oracle is a correctness ceiling and sanity baseline, not a neural model.

## Evaluation

Report:
- full-sequence exact match;
- byte-level exact accuracy;
- EOS/length accuracy;
- exact match by value-length bucket (2–4, 5–8, 9–12, 13–16 bytes);
- exact match by key-length bucket;
- exact match by ASCII vs UTF-8 payload;
- updated-key vs untouched-key exact match;
- each update profile and fact-count stratum;
- OOD map-macro exact match;
- route/unknown accuracy if absent-key queries are retained;
- all negative-control scores;
- exact trainable parameter count and checkpoint reload validation.

## Proposed promotion gate

A candidate may pass the v5.2 mechanism gate only if all nine model-dataset cells (model seeds 17/29/43 × dataset seeds 20261218/19/20) satisfy:

- train sequence exact match ≥ 99%;
- overall OOD sequence exact match ≥ 95%;
- each OOD value-length bucket ≥ 90%;
- ASCII and UTF-8 OOD exact match each ≥ 90%;
- updated-key and untouched-key OOD exact match each ≥ 90%;
- each held-out update profile ≥ 90%;
- first/latest/query-modulo/shuffled-value controls remain ≤ 15%;
- all checkpoints reload and preserve exactly 129,600 trainable parameters.

These are pre-registered engineering gates for this synthetic sequence-retrieval task, not general-language capability thresholds.

## Expected failure modes to diagnose

1. **Compression bottleneck:** 32-dimensional value slots may not preserve enough information for 16-byte payloads.
2. **EOS collapse:** the decoder may emit EOS too early or fail to stop.
3. **Length shortcut:** train and OOD length distributions must overlap only as specified; do not leak target lengths.
4. **UTF-8 byte errors:** one incorrect byte invalidates a full string and may break code-point boundaries.
5. **Slot binding errors:** correct key selection but wrong value sequence indicates memory binding or decoder conditioning failure.
6. **Write-controller dependence:** exact equality remains deterministic; v5.2 does not establish learned write-addressing.

## Later separate experiment: learned write addressing

Only after v5.2 sequence decoding is stable, compare:
- exact equality overwrite controller (v5.1/v5.2 baseline);
- learned similarity threshold;
- learned append-vs-overwrite classifier;
- contrastive key encoder with hard negative keys.

Use near-collision key pairs and paraphrase pairs. Measure false overwrite, missed overwrite, append/overwrite precision and recall, and downstream retrieval. Keep this separate from sequence-decoder changes so causal attribution remains possible.
