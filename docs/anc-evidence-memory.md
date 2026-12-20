# ANC sparse residual-gated evidence memory and native replay

## Motivation

The recurrent state is the fast working state. Even with a contraction bound and fast/slow traces, a fixed-dimensional state cannot preserve every detail of an arbitrarily long history. This experiment separates recurrent computation from archival evidence while keeping addressing and readout inside the ANC model.

The implementation adds an optional feature-return API to the exact ANC reference and a non-parametric evidence archive. It does not change the trainable parameter count or the default forward output.

## Proposed mechanism: ANC-RER

For each completed context span:

1. Process the span with the ordinary causal ANC model.
2. Form a semantic address from the mean final hidden representation.
3. Form a dynamic address from the final-layer fast/slow residual.
4. Estimate write novelty from the residual norm.
5. Discount redundant notes using maximum cosine similarity to existing semantic addresses.
6. Store the raw byte span, both addresses, source position, and write priority.

For a query:

1. Probe the query from a disposable copy of the caller's base recurrent state.
2. Build the query's semantic address and optionally its dynamic address with the same ANC model.
3. Retrieve a bounded top-k set using a weighted cosine score. The default is semantic-only; the dynamic residual is an opt-in ablation.
4. Sort retrieved notes back into original document order.
5. Replay the raw bytes through ANC from the original base state, then process the query again for answer logits.

The query-probe state is not used as the answer state. This prevents the probe from consuming the recurrent state twice. The bank is non-parametric and kept on CPU between reads.

## Exact contracts

- Default ANCOmegaModel.forward keeps its previous return type.
- return_features=True exposes the final causal hidden stream without adding trainable weights.
- A note is written only after its full span has been processed; later query information cannot affect its address or write priority.
- The write priority uses fast-minus-slow state residual magnitude and semantic diversity.
- Retrieval defaults to semantic-only scoring; callers can opt into a dynamic residual contribution using `semantic_weight` and `dynamic_weight`.
- Replayed tokens are selected from stored original byte spans and restored to document order.
- The current answer helper requires model.eval().
- The initial implementation supports one conversation stream per evidence bank. Batched routing and online differentiable writes are separate follow-ups.

## Research positioning

This design draws on recent results without importing their measurements:

- NoteBank (Oct 2026) separates sparse evidence storage from recurrent computation, uses native feature addressing, and replays retrieved raw spans. Its paper reports 70.3% mean accuracy over six RULER retrieval tasks at one million tokens for its evaluated Gated DeltaNet model, versus 1.7% without NoteBank; this is not an ANC result. https://arxiv.org/abs/2610.15715
- Hierarchical Memory Mamba (Aug 2026) separates fast recurrent state, paragraph-level working memory, and persistent compressed long-term memory. https://arxiv.org/abs/2608.02347
- Linear Attention Architectures (Jul 2026) compares DeltaNet, Gated DeltaNet, Kimi Delta Attention, and Gated DeltaNet-2; its 350M / 15B-token study reports trade-offs among validation loss, throughput, optimizer, and cross-layer value routing. https://arxiv.org/abs/2607.07953
- ParaRNN (ICLR 2026) uses Newton iterations and parallel reductions to train nonlinear recurrences in parallel. Its reported results motivate ANC's parallel-solver track but do not establish that its speedups transfer to ANC. https://proceedings.iclr.cc/paper_files/paper/2026/hash/57d8ebf4c2f050a6485f370d47656a9e-Abstract-Conference.html

## Evidence and promotion gates

The synthetic address probe checks the index and key/value binding path only. It does not train an address encoder, test language semantics, or establish long-context reasoning. Promotion requires:

1. Trained ANC-native addresses on real text.
2. Query-key retrieval compared with random, shuffled-binding, no-read, and oracle controls.
3. Teacher-forced versus replayed-query logits and state parity.
4. Independent context documents and multiple seeds.
5. Accuracy by evidence position, note age, note count, and query type.
6. End-to-end latency and memory measurements, including CPU/GPU transfer and replay cost.
7. Same-budget comparison against recurrent-only ANC, fast/slow-only ANC, a packed ANN archive, and a strong attention baseline.

The 2026-12-20 matched v2 ANC address sweep found that semantic-only matched or exceeded the tested dynamic mixtures on unseen compositions and template-shift evaluation. The default therefore uses semantic-only scoring; dynamic residual weights remain available for controlled ablations.

The current implementation is an experimental inference-time memory path, not a proven AGI capability.
