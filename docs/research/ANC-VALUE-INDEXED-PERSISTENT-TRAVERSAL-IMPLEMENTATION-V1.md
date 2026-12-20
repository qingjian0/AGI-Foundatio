# ANC Value-Indexed Persistent Traversal — implementation v1

Date: 2026-12-20  
Base: \`integration/anc-omega-byte-eval-v1\` at \`1eacead9dac1b2fafdde77399c63d9b322cda48e\`  
Status: executable research candidate; not promoted to the default retrieval path.

## What is implemented

\`src/agi_ai/anc_value_traversal.py\` adds a caller-owned cursor for each query stream over the existing packed ANC IVF index. It does not change the trained model, the evidence archive schema, or the packed index.

The controller:

1. Uses the existing IVF search as the global anchor on the first query.
2. Builds a small centroid-neighbour graph once from the current IVF centroids.
3. Reuses the previous address-space cursor for a related query and scans a bounded set of nearby IVF lists.
4. Re-anchors globally when query cosine drift crosses a threshold, the nearest centroid is outside the reachable neighbourhood, or the local-hop budget is exhausted.
5. Accepts delayed downstream reward after retrieval and updates a directed edge-utility EMA. Feedback affects later local candidate ordering only; it is never available to the current query decision.

The cursor is explicit caller state, so independent conversations/streams do not share traversal history. The graph keeps the original source bytes and evidence IDs untouched.

## Exactness and state contract

- Global routes delegate to the existing \`ANCEvidenceIVFIndex.search\` contract.
- A local route returns the exact Top-K result over the selected clusters, using the index's deterministic score-descending/row-ID-ascending merge and bounded decode blocks.
- A local route is **not globally certified** against unvisited clusters. Its \`certified\` flag remains false.
- Drift, unreachable anchors, and hop-budget exhaustion route back through global IVF.
- Feedback rewards are bounded to \`[0, 1]\` and update only an observed directed transition.
- Per-stream cursor state is \`O(d)\`; the reverse row-to-cluster map is \`O(N)\` int32; the centroid graph is \`O(Ck)\` for \`C\` populated clusters and \`k\` neighbours.

## Benchmark protocol

\`scripts/bench_anc_value_traversal.py\` compares persistent traversal with fixed \`nprobe=4\` IVF on controlled clustered vectors. The default CI protocol uses three seeds, 20,000 address vectors, 64 IVF clusters, 96 queries per stream, four query-reuse rates (1%, 10%, 50%, 90%), and both stable-topic and abrupt-midstream-shift conditions: 24 streams and 2,304 queries total.

It records target-topic hit rate, exact Top-1 row-ID agreement with global IVF, scanned-row fraction, P50/P95 route latency, global re-anchor count, index/cursor bytes, and process peak RSS. The target-topic metric is deliberately coarse: multiple rows can be relevant to one synthetic topic. Exact row-ID agreement is reported separately so the benchmark cannot hide changes behind that multi-positive label.

The benchmark is a routing-mechanics test, **not** a real-text semantic retrieval, answer-quality, long-context, or AGI evaluation. A follow-up must use independently held-out real documents and multiple complementary gold evidence spans, then measure answer NLL/EM, evidence-set recall, provenance, and full replay cost.

## Research alignment

- [When to Memorize and When to Stop: Gated Recurrent Memory for Long-Context Reasoning (ICML 2026)](https://proceedings.mlr.press/v306/sheng26b.html) motivates explicit update/exit control; ANC's hop limit and drift guard are a smaller deterministic controller, not a reproduction of its learned gates.
- [Learning to Remember: End-to-End Training of Memory Agents for Long-Context Reasoning (EMNLP 2026)](https://aclanthology.org/2026.emnlp-main.1299/) motivates evaluating memory operations by downstream QA utility rather than retrieval alone; this implementation exposes delayed reward feedback but does not train an RL policy.
- [Memory-Centric Continual Learning for AI Agents (2026)](https://arxiv.org/abs/2610.29357) motivates testing retention under interference, adaptation to change, and transfer. The abrupt-shift stream is only a controller smoke test for that broader protocol.
- [Bit-Aware Scaling Laws for Memory-Bounded Dense Retrieval (2026)](https://arxiv.org/abs/2612.05551) motivates accounting for representation/index bytes jointly with retrieval quality; this benchmark reports index and cursor storage separately.

## Promotion gate

Keep this path experimental until it improves end-to-end retrieval plus replay cost on real held-out text without a material loss in exact evidence recall or answer quality, and remains stable across seeds, overlap rates, and abrupt shifts. A synthetic routing win is not sufficient to replace global IVF as the default.
