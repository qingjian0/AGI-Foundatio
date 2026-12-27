# Fact-segmented retrieval v1

**Status:** B4 first full pilot completed below promotion threshold; routing architecture revision is under test.
**Motivation:** the B0–B3 1,000-step experiment showed that a free pointer over every prompt byte is poorly aligned with the task. B2 learned some localization/copy behavior but failed unknown-key handling; B3 mostly routed to autoregressive UNKNOWN. The next experiment removes the unconstrained byte-span search.

## B4: shared key matcher + deterministic value-span extraction

1. Parse each fact into exact UTF-8 byte spans for its key and value.
2. Encode the full prompt with the candidate backbone.
3. Pool the hidden state over the query-key span.
4. Pool each fact-key span with the same projection weights.
5. Score each fact using scaled dot-product similarity between the query representation and each fact-key representation.
6. Build route features from the query vector and the fact-score distribution (best score, second-best score, margin, and log-partition); classify answerable vs absent-key only after observing query-to-fact evidence.
7. At inference, choose the highest-scoring fact only when the route says answerable; copy the value bytes from that selected fact's parsed value span.

The parser supplies structural boundaries only. The neural model selects the matching fact key; inference does not receive the gold target index or value.

## Controls, split, and promotion gate

Compare B0 autoregressive, B3 global byte-pointer + route, B4 segmented matcher, symbolic exact lookup, and oracle fact-selection upper bound. Retain 27 conditions (4/8/12 facts × front/middle/end × 2/4/6 digit values), 1:1 absent-key negatives, disjoint train/OOD value namespaces, randomized fact order, and per-example OOD key renaming and deterministic fact-order shuffling.

Report answerable-only fact selection, target-value match after selected-fact extraction, extraction integrity, answerable-route accuracy, unknown accuracy, joint exact match, route counts, per-condition metrics, parameter counts, and latency. Because values are unique within each prompt and extraction is deterministic from the selected fact, target-value match is mathematically coupled to fact selection; it is diagnostic, not an independent learned-copy score. Require fact selection, unknown accuracy, and joint exact match to reach 90%, plus 100% extraction integrity, on seeds 17, 29, and 43 before promotion. This is a structured synthetic retrieval benchmark, not a general language capability score.

## Implementation

- src/agi_ai/retrieval_segments.py: strict parser and byte-span contract.
- scripts/run_retrieval_b4.py: shared query/key matcher, evidence-conditioned route head, training loop, model-selected fact inference, deterministic value extraction, and evaluation.
- The first 1,000-step Seed17 pilot (commit 0954759) scored approximately 50% on all four OOD metrics and did not pass. The query-only route head was identified as structurally under-informed; the revised route head consumes fact-match score statistics.
- Automatic PR/push CI is limited to contract tests and a 2-step smoke. The 1,000-step pilot is gated behind manual workflow dispatch to avoid launching expensive pilots on every code commit.
- tests/test_retrieval_segments.py and tests/test_retrieval_b4.py: parser and B4 contracts.
- .github/workflows/fact-segmented-retrieval-b4.yml: PR smoke validation.
