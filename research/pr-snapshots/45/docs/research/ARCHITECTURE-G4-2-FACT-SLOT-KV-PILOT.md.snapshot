# G4.2 Fact-Slot KV Retrieval Pilot v0.1

## Objective

G4.1 established that the B0-B3 byte-level baseline, position classifier, and unrestricted prompt-byte pointer did not generalize to answerable retrieval OOD. The next experiment isolates a more task-aligned memory primitive: one explicit key/value slot per parsed fact.

This is a mechanism study for EPI-005's retrieval hypothesis. It is not a general language-model benchmark and does not produce an AGI ranking.

## Model

- Parse each prompt into its fact list and query key.
- Create exactly one slot for every \`key=value\` fact, independent of prompt byte length.
- Use one shared byte-level bidirectional GRU encoder for query keys and stored fact keys.
- L2-normalize both representations and score each fact slot by cosine similarity to the query representation.
- Train the slot selector with cross-entropy on answerable examples.
- Train an Unknown/answerable router from the top similarity and top-1/top-2 margin.
- At inference, select the highest-scoring slot if the router accepts the query; otherwise return \`UNKNOWN\`.
- Copy the selected slot's original value string deterministically. The value copier is deliberately not learned in v0.1, so reported results isolate fact selection and unknown routing rather than autoregressive value generation.

The exact-match query/key representation is a structural inductive bias. High retrieval scores would demonstrate that fact-slot content addressing solves this synthetic task, not that the base LM has acquired broad language understanding.

## Data and controls

- Reuse G4 stress splits: Assignment OOD, Key OOD, Format OOD, and Unknown OOD.
- Keep the established 64-key namespace and four-digit key shape.
- Reserve held-out Unknown keys before generating training Unknown queries.
- Reuse paired absent keys across Assignment/Format views of the same underlying examples.
- Require train Unknown keys to be disjoint from every OOD Unknown set.
- Use 4 examples per fact-count bucket (4/8/12/16/24/32) in v0.1. That yields 24 answerable plus 24 Unknown training examples. This preserves the 64-key namespace's finite unique-key budget while keeping train and held-out Unknown sets disjoint.
- Run seeds 17 and 29, 400 optimizer steps, batch size 16, CPU.
- Oracle controls return the gold prompt-derived slot and copy its raw value. These are data-contract upper bounds, not model scores.

## Metrics

For each OOD split and fact-count bucket, report:
- answerable-only exact match;
- key localization accuracy;
- raw-value copy exact match after accepted routing;
- false-Unknown rate on answerable rows;
- Unknown accuracy and Unknown false-accept rate;
- joint exact match, shown separately from answerable retrieval;
- mean maximum query-to-slot similarity for answerable and Unknown examples;
- optimizer duration and loss.

Unknown-only evaluation has no answerable denominator; answerable-only metrics are null there.

## Acceptance gate

1. Tests prove identical query/fact keys share the same encoder and the correct slot receives the highest similarity.
2. Train Unknown keys are disjoint from held-out Unknown keys.
3. Assignment and Format views reuse identical absent keys for paired examples.
4. Oracle slot/copy controls are exact.
5. Both seeds report complete metrics with no silent truncation or missing artifacts.
6. Results are compared to B0-B3, but the new mechanism is not fused into EPI-005 or promoted solely on this synthetic result.

## Source files

- \`scripts/run_retrieval_kv_slot_v01.py\`
- \`tests/test_retrieval_kv_slot_v01.py\`
- \`.github/workflows/architecture-g4-2-kv-slot-pilot.yml\`

## Status

Protocol and implementation committed. Awaiting Actions tests and the two-seed pilot artifacts. No G4.2 model result is claimed until both artifacts are inspected.
