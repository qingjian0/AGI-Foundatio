# Candidate C v5.2 — compositional-key and address-generalization plan

**Status:** protocol specified; v5.2 parser/generator/runner and a 30-cell, 400-update calibration workflow added. Results remain pending until the aggregate artifact is inspected.  
**Prerequisite:** finish the v5.1 unseen-seed confirmation matrix before interpreting v5.2 as an architecture progression.  
**Parameter target:** retain exactly 129,600 trainable parameters for the first controlled comparison.

## 1. Why v5.2 is a different test

The v5.1 randomized schedule experiment now shows a strong signal on its current task: the learned query reader can recover the right one-byte value under unseen write-event schedules. However, its key and value symbols are each one byte drawn from a small printable-ASCII alphabet. The overwrite writer also recognizes a repeated key by exact equality of its encoded key vector and replaces the existing slot deterministically.

Those choices are useful for isolating read addressing, but they leave open several questions:

1. Can the query encoder compose a key from multiple byte components, rather than identify a single symbol?
2. Can it retrieve values for full key combinations absent from the training maps?
3. Does performance survive larger maps and more distractor writes?
4. Does the read head depend on content similarity, or exploit a narrow byte-symbol / slot-count shortcut?
5. How does retrieval degrade when the query key is corrupted or partially observed?

V5.2 should change the key representation and map distribution while holding the memory module, parameter count, optimization protocol and value alphabet fixed wherever possible.

## 2. Key representation

### 2.1 Two-byte composite keys

Represent each key as two byte IDs, serialized in prompts as four hexadecimal characters:

- key ID is an integer in a fixed range and is encoded as exactly two bytes;
- the prompt form <KEY>hhhh contains the two bytes in hex, not a single Unicode character;
- the query form <QUERY>hhhh<ANSWER> uses the identical encoding;
- the parser decodes hex into a two-token torch.long span;
- key and query prefixes remain separate in the recurrent span encoder (K and Q).

The first two-byte stage should use a fixed, safe byte alphabet so the prompt remains ASCII and parsing cannot collide with markup delimiters. For example, use 64 allowed byte values per position, giving 4,096 possible composite keys. Keep the value alphabet at 64–256 single-byte symbols in this first stage. This isolates compositional key addressing without simultaneously changing value decoding.

### 2.2 Controlled split by composition

The train/OOD split must be defined over complete two-byte key combinations, not only over independently randomized maps:

- shuffle all 4,096 complete pairs using a fixed dataset seed, then hold out 25% for OOD;
- if either partition lacks any byte value in either key position, deterministically retry with seed + attempt until both have full marginal coverage;
- assert train/OOD pair disjointness and zero overlap for map hashes, write-history hashes and canonical event signatures;
- record first-byte and second-byte coverage separately for both partitions;
- do not use a linear arithmetic rule for the holdout boundary, which could expose a learnable modular pattern.

This makes the first generalization test compositional: the individual byte components have training exposure, but the full key pair does not.

## 3. Dataset matrix

Keep the v5.1 four write-history profiles initially:

1. one update to one selected key;
2. two updates to the same key (latest-write-wins);
3. two updates to distinct keys;
4. four updates to distinct keys.

Use fact counts 4, 8, 16, 32 and add 64 facts. Keep multiple queries per map and report both query-micro and map-macro exact match. Do not count repeated queries over one map as independent maps.

Add separately reported stress strata:

- **Distractor density:** increase unrelated key/value writes while the target key is unchanged.
- **Query-key substitution:** alter the first byte, second byte, or both bytes of the query key. Report exact and near-match retrieval; do not fold these perturbed queries into the uncorrupted OOD score.
- **Repeated-key overwrite:** same exact two-byte key is updated multiple times; target is the final value.
- **Similar-key interference:** include keys sharing the first byte, second byte, or both components close in Hamming distance.
- **Order shift:** hold the full map fixed while changing interleaving order, separately from unseen key-combination maps.

## 4. Matched controls

Every trained checkpoint must be evaluated without retraining under:

- learned content read;
- shuffled value slots;
- permuted values;
- latest-slot;
- first-slot / position-only;
- query-modulo-slot;
- disabled read;
- no-write;
- symbolic oracle.

Preserve the same key/query bytes, fact count, event history and map across each paired control. A learned-read result is considered binding-sensitive only when it beats shuffled/permuted-value and non-content controls on matched examples.

## 5. Training and seed protocol

V5.1 discovered 200 updates as the minimum successful budget in its 5-model-seed × 2-data-seed discovery matrix; a separate 30-cell unseen-seed confirmation now compares 200 against 1,200 updates. Do not change the v5.2 optimizer budget until that confirmation is complete.

For v5.2:

- use at least 10 model initialization seeds and 3 dataset-generation seeds;
- pair every learned condition with the same seed/map control conditions;
- keep the parameter count at 129,600 for the first pass;
- log optimizer updates and full-map query exposures separately;
- require train exact match = 100% before interpreting OOD;
- preserve weights-only checkpoint round-trip checks;
- report per-seed metrics and confidence intervals clustered by independent map, not by query.

## 6. Advancement criteria

A candidate v5.2 run can pass the first compositional-key gate only if:

1. every reported training cell reaches 100% train exact match;
2. OOD learned exact match is at least 95% on 4–32-fact seen-component/unseen-pair maps;
3. OOD learned exact match is at least 90% on 64-fact maps;
4. each fact-count and query-type subgroup is at least 90%;
5. learned read beats shuffled-values and latest-slot by at least 50 percentage points on matched OOD examples;
6. train/OOD key-pair, map, history and schedule hashes are disjoint;
7. no seed-specific collapse is hidden by pooled accuracy.

The query-perturbation strata are diagnostic in the first v5.2 pass. They should be reported as accuracy-versus-corruption curves and only become a hard gate after the expected robustness profile is calibrated.

## 7. Implementation order

1. Add a byte-safe v5.2 parser for fixed-width composite keys; add round-trip tests for zero bytes, high byte values, repeated keys and malformed hex.
2. Add deterministic key-pair partitioning with explicit train/OOD component and pair coverage reports.
3. Extend the dataset builder to 64-fact maps and assert all map/history/event hashes are disjoint.
4. Extend the runner to report query-key perturbation, distractor density and same-key overwrite strata independently.
5. Run symbolic-oracle and parser-only contracts before training.
6. Run a small parameter-matched calibration for training fit; only then expand to the full seed matrix.

## 8. Explicit interpretation boundary

V5.1 and the planned v5.2 experiment are synthetic byte-level associative-memory tasks. Even a successful compositional-key result would demonstrate only generalization on this controlled task family. It would not establish natural-language memory, open-domain retrieval, planning, general reasoning or AGI. A later language-model integration must be evaluated separately, with natural-language corpus splits, held-out retrieval tasks and matched non-memory baselines.


## 3.2 Coverage-only map integrity

When sampled maps do not expose all 64 byte values in both positions, add one deterministic 64-fact coverage map for that partition. Construct its keys by a deterministic bipartite perfect matching over that partition's own pair pool. The train coverage map may only use train pairs; the OOD coverage map may only use held-out OOD pairs. CI asserts both coverage maps cover all 64 values at each position and that their complete pairs remain inside their respective disjoint partitions. Coverage maps use zero updates and are separately identifiable in their schedule signatures.
