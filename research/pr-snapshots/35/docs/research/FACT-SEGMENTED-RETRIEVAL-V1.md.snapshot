# Fact-segmented retrieval v1

**Status:** design contract and parser implementation; neural experiment not yet run.
**Motivation:** the B0–B3 1,000-step experiment showed that a free pointer over every prompt byte is poorly aligned with the task. B2 learned some localization/copy behavior but failed unknown-key handling; B3 mostly routed to autoregressive UNKNOWN. The next experiment removes the unconstrained byte-span search.

## B4: shared key matcher + deterministic value-span extraction

The prompt grammar is structured: `F:key=value;key=value;...;Q=query_key <A>`.

1. Parse each fact into exact UTF-8 byte spans for its key and value.
2. Encode the full prompt with the candidate backbone.
3. Pool the hidden state over the query-key span.
4. Pool each fact-key span with the same projection weights.
5. Score each fact using scaled dot-product similarity between the query representation and each fact-key representation.
6. Add a route classifier for answerable vs absent-key queries.
7. At inference, choose the highest-scoring fact only when the route says answerable; copy the value bytes from that selected fact's parsed value span. For unknown keys, emit UNKNOWN.

The parser supplies only structural boundaries, not the target index or target value. The neural model must select the matching fact key. Once the fact is selected, value extraction is deterministic and does not require learning a free-form byte pointer.

## Required controls

- B0 autoregressive baseline.
- B3 previous global byte-pointer + route design, retained as historical comparator.
- B4 shared key matcher + parsed value span.
- Symbolic exact lookup as parser upper bound.
- Oracle fact selection as metric upper bound.

## Data and split rules

Keep the 27 existing conditions (4/8/12 facts × front/middle/end × 2/4/6 digit values), 1:1 absent-key negatives, and disjoint train/OOD value namespaces. Add OOD key renaming and fact-order randomization. Never pass gold target index or target value into the B4 inference path.

## Metrics and promotion gate

Report answerable-only fact-selection accuracy, answerable-only exact value copy, unknown accuracy, joint exact match, route counts, per-condition metrics, parameter counts, and latency. Require:
- OOD fact-selection accuracy >= 90%;
- OOD exact value copy >= 90%;
- OOD unknown accuracy >= 90%;
- joint exact match >= 90%;
- all thresholds met on seeds 17, 29, and 43.

This is a structured synthetic retrieval mechanism benchmark, not a general language capability score. Passing it is a prerequisite to natural-language retrieval tests, not proof of broad reasoning.

## Implementation

- `src/agi_ai/retrieval_segments.py`: strict parser and byte-span contract.
- `tests/test_retrieval_segments.py`: boundary, ordering, malformed-input, and exact-copy-source checks.
- Next implementation step: add B4 neural matcher runner and paired-seed workflow, then compare against B3 under the same data manifests and optimizer budget.
