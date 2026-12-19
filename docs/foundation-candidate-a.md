# Foundation candidate A: tied byte embedding + low-rank recurrent core

**Status:** executable hypothesis; not validated for general intelligence.  
**Budget:** exactly 129,600 trainable scalars.

## Exact parameter derivation

Use a byte alphabet of 256 values, a 360-dimensional state, and a rank-52 recurrent update:

| Tensor | Shape | Scalars | Function |
|---|---:|---:|---|
| E | 256 × 360 | 92,160 | UTF-8 byte input embedding and tied output projection |
| B | 52 × 360 | 18,720 | Project cognitive state into a low-rank recurrent workspace |
| A | 360 × 52 | 18,720 | Project the low-rank workspace back to state space |
| **Total** | | **129,600** | **Exact** |

The equality is structural:

\[
256\cdot360 + 52\cdot360 + 360\cdot52
= 92{,}160 + 18{,}720 + 18{,}720
=129{,}600.
\]

There are no trainable biases, normalization parameters, positional embeddings, output heads, or learned initial-state vectors. The input embedding and output projection use the exact same E storage. The initial state is fixed zero. UTF-8 byte encoding/decoding is deterministic and contains no learned tokenizer.

## Computation

For a row-vector state \(h_t\in\mathbb{R}^{360}\) and byte \(x_t\in\{0,\ldots,255\}\):

\[
r_t=h_tB^T\in\mathbb{R}^{52},
\]
\[
h_{t+1}=\tanh(E[x_t]+h_t+r_tA^T),
\]
\[
\ell_{t+1}=h_{t+1}E^T\in\mathbb{R}^{256}.
\]

The same state transition can consume any UTF-8 serialized input: natural language, structured observations, action descriptions, memory records, tool results, and control markers. This gives one common sequence interface, not proof that the model will learn the semantics of those streams.

## Why this is a better first candidate than a lone 360 × 360 matrix

- The parameter budget includes a trainable input representation and a tied output path.
- Every trainable scalar participates in a concrete forward graph.
- The model can be trained end-to-end from raw UTF-8 bytes without a pretrained tokenizer or external model.
- The recurrent update is explicitly capacity-limited (rank at most 52), making its bottleneck measurable.
- The complete trainable inventory is only three tensors, making exact accounting straightforward.

## Critical limitations and likely failure modes

1. **Language capacity:** 129.6K parameters is extremely small for broad language competence. Byte-level output has a 256-way softmax at every step and long sequence lengths.
2. **Memory:** the only learned dynamic memory is the 360-dimensional recurrent state. There is no separate trainable read/write memory mechanism yet.
3. **Reasoning:** no explicit object binding, variable binding, search, causal graph, planner, or verifier exists. Such abilities would have to emerge from the recurrent dynamics and serialized training tasks; this is an unproven and likely severe bottleneck.
4. **Low-rank dynamics:** the recurrent correction has rank at most 52 before the nonlinearity. It may be too restrictive for disentangled state, memory, planning, and language.
5. **Optimization:** tied embeddings and recurrent credit assignment may be unstable or inefficient. Gradient clipping, truncated BPTT, and careful sequence-length curricula may be necessary; these do not add model parameters.
6. **Throughput:** a Python time-step loop and byte-level decoding are not expected to meet high throughput targets without kernel fusion or a more parallel computation model.
7. **Modality:** serializing images/audio as text is not an adequate perception system. Non-text modalities require a specified parameter-budgeted encoder or an explicitly limited deterministic representation.

## Required experiments before accepting candidate A

### A0 — Engineering validity
- Assert exactly 129,600 unique trainable scalars.
- Assert exactly three trainable tensors and no hidden learned state.
- Check gradients reach E, A, and B.
- Verify chunked streaming equals whole-sequence execution.
- Verify UTF-8 round-trip and malformed-byte handling.

### A1 — Learning feasibility
- Train byte-level next-byte prediction on a documented small corpus.
- Report train/validation bits per byte, perplexity, gradient norms, throughput, and memory.
- Compare against byte unigram, byte n-gram, and parameter-matched recurrent baselines.
- Use corpus de-duplication and document contamination checks.

### A2 — Cognitive capability probes
- Compositional generalization with held-out combinations and rule families.
- Delayed recall with distractors and capacity curves.
- Multi-step algorithmic tasks with length extrapolation.
- Causal intervention and counterfactual prediction in generated environments.
- Goal-conditioned planning against reactive and symbolic baselines.
- Calibration and selective abstention under OOD inputs.

### A3 — Architecture falsification
Compare candidate A with parameter-matched alternatives: full-rank recurrent model with a different state width, GRU-style gated recurrence, low-rank MLP transition, and an explicit external-memory algorithmic baseline. Keep data and compute budgets matched. Run at least five seeds for capability comparisons.

Reject or redesign candidate A if it cannot learn stable byte prediction, if its cognitive-task performance collapses under held-out compositions, or if gains disappear against matched baselines. Passing A0 proves only implementation/accounting correctness. Passing A1 proves only small-corpus sequence learning. Neither proves AGI.

## Decision

Candidate A is the first executable parameterization because its accounting is exact and its input/output path is explicit. It is not yet the selected Foundation architecture. Candidate B must explore structured state and external memory under the same exact budget before an architecture freeze.


## Measured retrieval status (2026-12-10)

Candidate A remains an executable hypothesis, not a selected architecture. In the five-seed delayed-retrieval pilot it scored 0/40 free-running exact match on train and 0/40 on OOD (100 steps, batch 4, eight examples per split). Teacher-forced byte accuracy was 14.64% train and 9.29% OOD; mean CPU elapsed time was 15.97 seconds per seed in corrected Run #82.

In corrected Run #82, the four-stage curriculum had 0% train/OOD free-running and teacher-forced exact match at every stage. Train/OOD byte accuracy by stage was 24.40/5.36%, 23.81/16.07%, 14.29/6.55%, and 15.48/7.74%. The nested 1/2/4/8-example curve also had 0% exact match throughout; train/OOD byte accuracy was 28.57/4.17%, 30.95/8.33%, 11.90/7.14%, and 7.14/1.79%. These partial-byte scores do not establish retrieval. Candidate A must still be compared with a parameter-matched GRU/MLP and evaluated with more capable task interfaces before any architecture decision.


### Vocabulary-matched copy/lookup V3

Candidate A achieved 24/24 train exact match and 7/24 OOD exact match (29.17%) across seeds 17/29/43. Per-seed OOD was 3/8, 1/8, and 3/8. Mean CPU time was 2.18 seconds/seed. Candidate A learned the seen examples but generalized only partially to held-out prefix/symbol pairings; this is a narrow synthetic result, not a broad capability claim.


### Twelve-seed compositional copy replication

Across 12 seed/permutation splits, Candidate A achieved 96/96 train exact match and 37/96 OOD exact match (38.54%). Candidate B achieved 83/96 OOD exact match. A's OOD result was lower than B's in all 12 paired splits. Mean CPU time was 1.40 seconds/seed. This establishes a reproducible baseline gap on the current synthetic pairing task, not a general capability score.


### Five-seed parameter-matched controls

Candidate A achieved 120/120 train exact match and 59/120 OOD exact match (49.17%), with mean runtime 1.74 seconds/cell. Candidate B scored 106/120 OOD (88.33%) and the parameter-matched causal MLP scored 63/120 (52.50%). A was below B by 39.17 percentage points and below MLP by 3.33 points on aggregate. This is a narrow synthetic held-out-pairing benchmark, not a broad capability result.
