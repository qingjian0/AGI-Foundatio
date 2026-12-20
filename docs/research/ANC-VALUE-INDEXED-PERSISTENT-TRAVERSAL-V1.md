# ANC Value-Indexed Persistent Traversal (VIPT) — research proposal v1

Date: 2026-12-20  
Status: first persistent local-routing prototype implemented and CPU-validated on synthetic clustered streams; value-aware graph learning, natural-language retrieval, and end-to-end ANC capability remain unvalidated.

## 1. Why this is the next bottleneck

The current ANC evidence path now has three working pieces:

1. ANC-native causal hidden features create semantic note/query addresses.
2. A bounded evidence bank stores raw spans and replays retrieved evidence through the same ANC model.
3. A packed INT4 spherical IVF index compresses semantic addresses and accelerates lookup.

The current 7,552-parameter address diagnostic also supplies a clear design choice: semantic-only addressing matches or beats the tested fast-minus-slow residual mixtures. Cross-template augmentation improves held-out template transfer, but reduces unseen-composition retrieval. The default should therefore remain semantic-first until a new address signal wins on held-out capability.

The next capability gap is **multi-evidence selection across a stream of related queries**, especially when answers require complementary facts. The first persistent cursor prototype now routes correlated synthetic query streams through a bounded centroid neighbourhood and re-anchors on drift. It does not yet learn value-aware graph edges, select complementary evidence sets, or validate natural-language retrieval. The evidence writer still stores fixed spans, and current read selection ranks notes independently by query cosine. See `ANC-PERSISTENT-LOCAL-TRAVERSAL-RESULTS-V1.md` for matched benchmark evidence.

## 2. Audit of nearby repository work — avoid duplicate prototypes

The integration branch already contains several adjacent experiments:

- \`scripts/native_retrieval_utility.py\`: a learned within-sequence query/key/value retrieval module with baseline, joint, and supervised retrieval modes. It is not a persistent external evidence archive or a cross-query traversal head.
- \`scripts/native_multihop_memory.py\`: a small synthetic 32-node multi-hop key/value task with disjoint train/test edge offsets. It does not write/replay raw spans through \`ANCEvidenceBank\`.
- \`scripts/native_certified_retrieval.py\`: an interval/error-bound candidate filter that certifies exact retrieval relative to a full precision reference. It is not a utility-organized address space.
- \`scripts/native_pointer_feedback.py\`, \`native_state_feedback.py\`, and \`native_state_replay.py\`: recurrent pointer/state feedback and replay contracts, not an episodic external-memory index.
- The current packed IVF is the first directly integrated compressed index for \`ANCEvidenceBank\`.

VIPT therefore combines these research axes rather than replacing them: external raw evidence, native replay, query-conditioned retrieval utility, and a persistent local traversal state.

## 3. Research basis and limits

- **NoteBank** separates recurrent computation from sparse episodic storage, uses native backbone features for writing/addressing, and replays selected raw evidence through the same backbone. Its paper reports large retrieval gains at one million tokens for its evaluated pretrained models; those measurements are not ANC results. https://arxiv.org/abs/2610.15715
- **Memory Caching** increases effective recurrent memory by caching hidden-state checkpoints, with gated and sparse-selective variants. This motivates a separate state-checkpoint tier rather than forcing every historical detail into the recurrent state. https://proceedings.mlr.press/v306/behrouz26a.html
- **ATLAS** identifies memory capacity, online-only updates, and weak fixed-size memory management as distinct limitations. This motivates training the memory manager using both current and prior evidence rather than optimizing only the latest write. https://proceedings.mlr.press/v306/behrouz26b.html
- **Retrieval as Traversal** proposes separating content from address and organizing addresses by expected retrieval value, with persistent local movement across related queries. Its reported proof of principle uses fixed geometry on a small MiniGrid memory task; the paper explicitly does not validate learned address geometry or repeated retrieval. Treat VIPT as a hypothesis to test, not an established result. https://arxiv.org/abs/2610.40545
- **Memory-centric compression survey** frames writing, offloading, recall, retrieval/injection, materialization, eviction, consolidation, and forgetting as a budgeted information lifecycle. VIPT should report all of those costs, not only index lookup latency. https://arxiv.org/abs/2610.21165

## 4. Proposed architecture

VIPT keeps memory content independent of the address used to reach it.

### 4.1 Content record

Each evidence record stores:

- original byte/token span and exact source position;
- ANC-native semantic address;
- provenance and source/document identity;
- temporal/version metadata for updates and contradictions;
- estimated future utility, observed retrieval utility, and write cost;
- optional state checkpoint reference, stored separately from the raw span.

The raw span is the evidence. The address is a navigation key, never a replacement for the source content.

### 4.2 Value graph over addresses

Create a sparse graph over evidence addresses. An edge between notes \(i\) and \(j\) represents **conditional complementarity**, not mere semantic similarity.

For query \(q\), selected evidence set \(S\), and note \(i\), define the measurable marginal evidence value as:

\[
\Delta_i(q,S)=\mathcal{L}(q,S)-\mathcal{L}(q,S\cup\{i\}),
\]

where \(\mathcal{L}\) is a held-out answer-token negative log-likelihood after ANC replays the selected source spans. Positive \(\Delta_i\) means the added note improves the answer.

A budget-adjusted selection score is:

\[
G_i(q,S)=\Delta_i(q,S)
-\lambda_t\,T_i
-\lambda_r\,R_i(S)
-\lambda_l\,C_i,
\]

where \(T_i\) is injected token cost, \(R_i(S)\) is redundancy against already selected notes, and \(C_i\) is measured retrieval/replay cost.

The index geometry should place notes with high conditional co-utility in reachable local neighbourhoods, while discouraging redundant notes from consuming the same retrieval budget. This differs from clustering only by cosine similarity.

### 4.3 Persistent traversal head

Maintain a compact per-stream cursor:

\[
H_t=(a_t,q_{t-1},S_{t-1},u_t),
\]

where \(a_t\) is the current address-space location, \(q_{t-1}\) the previous query feature, \(S_{t-1}\) recent selected evidence IDs, and \(u_t\) a confidence estimate.

For a new query:

1. Use the existing IVF index as a global anchor when a stream starts or the query shifts sharply.
2. Otherwise inspect a bounded neighbourhood around the prior cursor and follow the transition with the highest estimated conditional evidence value.
3. Expand locally while the next note's marginal utility exceeds its token, redundancy, and latency cost.
4. Replay selected raw spans through ANC from the caller's base state.
5. Update the cursor from the query, retrieved evidence, and answer-state feedback.
6. Re-anchor globally when local confidence falls below a calibrated threshold, on document/version changes, or after a bounded number of local steps.

The traversal is an inference-time cache of *where useful evidence tends to be*, not a cache of unsupported answers. Evidence still has to be read and replayed.

### 4.4 Learned write and consolidation policy

Replace fixed-chunk-only writing with a boundary-aware span proposal stage. A candidate span is admitted when its expected future utility, novelty, provenance quality, and persistence value exceed its storage and replay costs. Updates create versioned records rather than silently overwriting historical evidence. Consolidation may connect or summarize notes, but must retain source links and support replay of original evidence.

The learned policy must use delayed retrieval feedback without leaking future query labels into write-time features.

## 5. Falsifiable hypotheses

- **H1 — value geometry:** under an equal evidence-token budget, value-indexed neighbourhoods retrieve a more complementary evidence set than semantic cosine clustering on multi-hop questions.
- **H2 — persistent cursor:** for correlated query streams, persistent local traversal reduces centroid evaluations and total retrieval latency versus restarting global IVF routing on every query, without reducing answer accuracy.
- **H3 — safe re-anchor:** a calibrated uncertainty gate restores global routing on abrupt topic shifts and prevents error accumulation.
- **H4 — lifecycle policy:** boundary-aware write/eviction plus versioned updates improves long-horizon answer accuracy at fixed archive bytes compared with fixed-span novelty replacement.
- **H5 — replay grounding:** retrieved source spans improve answer-token NLL and exact evidence attribution versus no-read, random, shuffled-binding, and address-only controls.

## 6. Required experiment

Use three independent seeds and held-out documents/entities/templates. Include streams with 1%, 10%, 50%, and 90% query overlap, plus abrupt topic changes.

Compare under equal model parameters, archive bytes, retrieved-token budget, and replay compute:

1. recurrent-only ANC;
2. current semantic full scan;
3. current packed IVF with fixed four probes;
4. certified adaptive IVF;
5. stateless top-k cosine plus replay;
6. MMR/diversity reranking plus replay;
7. VIPT with persistent cursor and utility-aware graph;
8. random, shuffled-binding, no-read, and oracle-evidence controls.

Report answer exact match and token NLL; evidence-set recall and complementarity; provenance correctness; retrieval/answer latency P50/P95; centroid evaluations; notes/bytes read; index bytes; process peak RSS; write/eviction churn; update/contradiction resolution; and recovery after query distribution shift.

A result counts only when the gain survives held-out documents and seeds, and the same-budget baselines are matched.

## 7. Promotion gates

Do not promote VIPT to the default ANC path until it demonstrates at least one of:

- statistically stable answer accuracy improvement at equal total cost; or
- equivalent answer accuracy with a material reduction in end-to-end retrieval plus replay cost.

It must also preserve source attribution, exact replay order, update/rollback correctness, and a reliable global re-anchor fallback. Synthetic graph navigation alone is insufficient.

## 8. Immediate implementation order

1. Build an offline stream benchmark using the existing IVF centroids and note IDs; compare global four-probe lookup with cursor-based local traversal.
2. Add abrupt-shift and unrelated-query controls; tune re-anchor thresholds only on a calibration split.
3. Add a utility-supervised reranker using answer-token NLL reduction as a delayed label.
4. Extend the benchmark to real held-out text with multiple complementary evidence spans.
5. Integrate only after the utility and stream-cost gates pass.

**Current status:** the proposal's first engineering slice now has a CPU research prototype on branch `research/anc-persistent-local-traversal-v1`: a centroid-neighbour graph, per-stream cursor, drift/confidence re-anchor, and bank-attached `EvidenceHit`/raw-span replay adapter. It has synthetic routing measurements described in `ANC-PERSISTENT-LOCAL-TRAVERSAL-RESULTS-V1.md`. The value-trained geometry, NLL-supervised utility labels, learned writer, versioned update manager, and real-text evaluation remain unimplemented.
