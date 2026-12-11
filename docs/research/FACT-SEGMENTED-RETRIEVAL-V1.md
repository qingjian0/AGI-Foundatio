# Fact-segmented retrieval v1

**Status:** parser contract and B4 matcher implementation are available in the linked implementation PR; smoke validation and full benchmark are pending.
**Motivation:** the B0–B3 1,000-step experiment showed that a free pointer over every prompt byte is poorly aligned with the task. B2 learned some localization/copy behavior but failed unknown-key handling; B3 mostly routed to autoregressive UNKNOWN. The next experiment removes the unconstrained byte-span search.

## B4: shared key matcher + deterministic value-span extraction

1. Parse each fact into exact UTF-8 byte spans for its key and value.
2. Encode the full prompt with the candidate backbone.
3. Pool the hidden state over the query-key span.
4. Pool each fact-key span with the same projection weights.
5. Score each fact using scaled dot-product similarity between the query representation and each fact-key representation.
6. Add a route classifier for answerable vs absent-key queries.
7. At inference, choose the highest-scoring fact only when the route says answerable; copy the value bytes from that selected fact's parsed value span.

The parser supplies structural boundaries only. The neural model selects the matching fact key; inference does not receive the gold target index or value.

## Controls, split, and promotion gate

Compare B0 autoregressive, B3 global byte-pointer + route, B4 segmented matcher, symbolic exact lookup, and oracle fact-selection upper bound. Retain 27 conditions (4/8/12 facts × front/middle/end × 2/4/6 digit values), 1:1 absent-key negatives, disjoint train/OOD value namespaces, randomized fact order, and per-example OOD key renaming and deterministic fact-order shuffling.

Report answerable-only fact selection, answerable-only exact value copy, unknown accuracy, joint exact match, route counts, per-condition metrics, parameter counts, and latency. Require all four OOD metrics to reach 90% on seeds 17, 29, and 43 before promotion. This is a structured synthetic retrieval benchmark, not a general language capability score.

## Implementation

- src/agi_ai/retrieval_segments.py: strict parser and byte-span contract.
- scripts/run_retrieval_b4.py: shared query/key matcher, route head, training loop, model-selected fact inference, deterministic value extraction, and evaluation.
- tests/test_retrieval_segments.py and tests/test_retrieval_b4.py: parser and B4 contracts.
- .github/workflows/fact-segmented-retrieval-b4.yml: PR smoke validation.
