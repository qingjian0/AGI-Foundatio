# Candidate C v5.1 Randomized Schedule and Position-Control Protocol

Date: 2026-12-11

## 1. Research question

Does the 129,600-parameter explicit-KV model retrieve the latest value by key after randomized, interleaved write histories, or can the result be explained by insertion/update position?

v5 achieved 14,718/14,720 OOD exact matches on its fixed schedule templates. This is a strong result for that protocol, but update targets were position-biased and the baseline set omitted a last-slot reader.

## 2. Experimental unit and event model

Represent each map history as a sequence of uniquely indexed events:

- A_i: append the initial key/value pair for key i.
- U_j: overwrite the value for an already appended key selected for update j.

A legal schedule is a topological ordering in which every U_j occurs after A_target(j). The canonical schedule signature records the full ordered event sequence and the target-key identity/index for every update. The signature must not include random byte values, so the same structural schedule can be counted across independently sampled maps.

For interleaving OOD examples, require at least one U event to occur before the final A event. Generate candidate permutations by seeded randomization and reject illegal sequences; do not silently repair an illegal schedule by moving events.

## 3. Randomized target selection

Select update targets independently of insertion position. For one update, sample any existing key uniformly. For multiple distinct-key updates, sample a subset uniformly without replacement. For repeated updates to the same key, represent that as a separate explicit profile and sample the key uniformly.

Report target-position histograms and verify that no insertion index is systematically overrepresented. Keep updated-key identity independent of query order.

## 4. Train/OOD split

Split on canonical full structural schedule signatures, not profile labels alone.

- Build a finite schedule pool per fact count and update-count profile.
- Shuffle the generated canonical signatures with the schedule RNG, then assign complete signatures to train or OOD before generating byte keys and values.
- Assert train-signature and OOD-signature sets are disjoint.
- Generate multiple independent map/value realizations per signature.
- Report signature counts, per-signature query counts, and performance for seen and unseen signatures separately.

Final-map hashes and full write-history hashes must also remain disjoint across train and OOD. A fixed dataset seed only measures initialization variation; use multiple dataset seeds or dataset replicas to estimate generation variance.

## 5. Read controls

Every control is evaluated using the same trained checkpoint and the exact same OOD examples.

1. learned: normal query-key content addressing.
2. latest_slot: read the value in the final occupied slot, independent of query key.
3. first_slot: read the first occupied slot.
4. query_modulo_slot: deterministic query-code modulo slot baseline; do not call it stochastic random read.
5. permuted_values: permute values independently within each map while keeping keys fixed; record the seed/permutation, not a cyclic roll.
6. disabled: disable retrieval.
7. no_write: evaluate with empty memory.

The primary comparison is learned minus latest_slot, with paired per-map and per-query differences. Report both pooled exact match and map-macro exact match.

## 6. Writer invariants

Test append and overwrite behavior independently of model training.

For overwrite of an existing key:
- memory occupancy is unchanged;
- exactly one value slot changes;
- the matching key vector is unchanged;
- every non-target key and value vector is bitwise unchanged;
- repeated updates return the final written value;
- an absent key follows append semantics and increases occupancy by exactly one.

For append:
- occupancy increases by exactly one;
- all existing key/value slots remain bitwise unchanged.

Reject duplicate matching key slots or mixed append/overwrite behavior in a batch unless the implementation defines and tests explicit semantics.

## 7. Training and evaluation controls

Preserve the 129,600 parameter budget and report the parameter manifest. Keep model initialization seeds separate from dataset-generation seeds.

Record:
- per-group loss and group sample counts;
- group-balanced objective and query-count-weighted objective;
- number of optimizer exposures per fact count and schedule signature;
- train fit and OOD metrics by query type, fact count, update count, distinct updated-key count, target insertion position, and schedule signature;
- per-seed and per-dataset-replica results.

Do not compare v5.1 scores directly to v4/v5 as a single leaderboard number because the protocols differ.

## 8. Execution gates

Before a ten-seed run:
1. generator legality and oracle tests;
2. schedule-signature split-disjointness tests;
3. target-position balance tests;
4. writer-invariant tests;
5. latest_slot and every control-mode test;
6. lint and type/import checks;
7. one-seed smoke with checkpoint round-trip.

Ten-seed acceptance requires all seeds to pass the predeclared train-fit gate, no non-finite metrics, exact parameter count, disjoint map/history/schedule hashes, and complete per-query denominators.

## 9. Interpretation boundary

Even a successful v5.1 result supports only the tested synthetic byte-symbol memory protocol. The overwrite controller currently locates an existing slot through exact tensor equality; that is explicit deterministic control logic, not a learned write-addressing policy. No claim about natural-language memory, general reasoning, or AGI follows from this benchmark.
