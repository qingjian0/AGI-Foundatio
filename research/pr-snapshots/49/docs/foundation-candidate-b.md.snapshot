# Foundation candidate B: full-rank recurrence + associative episodic memory

**Status:** executable hypothesis; not validated for general intelligence.  
**Budget:** exactly 129,600 trainable scalars.

## Exact parameter derivation

Candidate B trades Candidate A's wider 360-dimensional state for a 240-dimensional state, a full-rank recurrent transition, and a learned content-addressed memory interface.

| Tensor | Shape | Scalars | Function |
|---|---:|---:|---|
| E | 256 × 240 | 61,440 | UTF-8 byte input embedding and tied output projection |
| W | 240 × 240 | 57,600 | Full-rank recurrent transition |
| Q | 22 × 240 | 5,280 | Query projection for episodic retrieval |
| K | 22 × 240 | 5,280 | Key projection for stored state vectors |
| **Total** | | **129,600** | **Exact** |

\[
256(240)+240^2+2(22)(240)
=61{,}440+57{,}600+5{,}280+5{,}280
=129{,}600.
\]

The input and output embedding is the same tensor E. There are no learned biases, normalization scales, output heads, or learned initial states. The episodic memory contains prior 240-dimensional hidden states and is not itself a trainable parameter tensor. Its capacity is a fixed runtime setting (default 256 entries).

## Computation

For state \(h_t\), memory entries \(M_t=[m_1,\ldots,m_n]\), and byte \(x_t\):

\[
q_t=Qh_t,\qquad k_i=Km_i,
\]
\[
\alpha_i=\operatorname{softmax}_i\left(\frac{q_t^Tk_i}{\sqrt{22}}\right),
\qquad r_t=\sum_i\alpha_i m_i,
\]
\[
h_{t+1}=\tanh(E[x_t]+h_t+Wh_t+r_t),
\qquad \ell_{t+1}=E h_{t+1}.
\]

(Implementation uses row-vector equivalents.) The new state is appended to a bounded FIFO memory. Memory addressing is differentiable over the retained entries. No trainable write gate or learned erase operation is included in this first version; those are deliberate omissions to keep the accounting exact and expose the limits of the design.

## Hypothesis relative to candidate A

Candidate B may outperform A on delayed recall, distractor resistance, and retrieval of earlier context because it can directly address a set of prior states instead of relying entirely on compression into one recurrent vector. Its full-rank recurrent transition may also be more expressive than A's rank-52 residual update.

B may nevertheless underperform because it has a smaller hidden state, memory attention can retrieve irrelevant states, and the fixed FIFO policy cannot learn what to retain or forget. It may also be slower due to per-step attention over memory.

## Critical limitations

- This is episodic state retrieval, not semantic long-term memory, consolidation, or knowledge abstraction.
- It does not yet implement explicit object binding, causal discovery, symbolic search, planning, or a verifier.
- The byte-level language interface is not evidence of competent language understanding or generation.
- Memory capacity is not equivalent to effective memory capacity; retrieval accuracy and interference must be measured.
- A learned query/key projection can still collapse or attend to superficial similarities; calibration and adversarial retrieval tests are required.

## Direct A/B experiment

Keep the total trainable parameter count exactly 129,600 for both candidates. Match data, optimizer-search budget, number of training tokens, compute budget, and seeds.

Measure:

1. byte-level validation bits/byte and sequence-length scaling;
2. delayed recall at multiple lags with distractors;
3. memory retrieval precision/recall and robustness to near-duplicate interference;
4. held-out compositional tasks and algorithmic length extrapolation;
5. causal intervention/counterfactual tasks;
6. goal-conditioned planning in unseen environments;
7. calibration under distribution shift;
8. wall-clock throughput, peak memory, and FLOPs.

Run at least five seeds for capability comparisons. Report per-seed results, mean, dispersion, and confidence intervals. Include a no-memory ablation for B, a rank-matched recurrent baseline, and an algorithmic external-memory baseline.

## Decision rule

Do not choose B merely because it has an explicit memory component. It wins only if memory-dependent tasks improve robustly without unacceptable regressions in language modelling, reasoning, compute, or calibration. If neither A nor B performs beyond simple baselines, reject both and redesign the state/update mechanism while preserving the 129,600 budget.


## Measured retrieval status (2026-12-10)

Candidate B remains an executable hypothesis, not a selected architecture. Its non-parametric FIFO memory capacity was increased from 128 to 256 to retain the full 189-byte delayed-retrieval prompt; this does not change its 129,600 trainable-parameter count.

In the five-seed delayed-retrieval pilot it scored 0/40 free-running exact match on train and 0/40 on OOD (100 steps, batch 4, eight examples per split). Teacher-forced byte accuracy was 13.57% train and 7.50% OOD; mean CPU elapsed time was 51.80 seconds per seed in corrected Run #82.

In corrected Run #82, the four-stage curriculum had 0% train/OOD free-running and teacher-forced exact match at every stage. Train/OOD byte accuracy by stage was 13.10/7.74%, 13.69/7.14%, 8.33/5.95%, and 16.07/7.14%. The nested 1/2/4/8-example curve also had 0% exact match throughout; train/OOD byte accuracy was 38.10/8.33%, 30.95/8.33%, 16.67/10.12%, and 16.67/8.93%. Candidate B was about 3.6× slower than A on the corrected CPU curve and showed no exact-match advantage. The explicit memory mechanism has not yet demonstrated a measurable benefit; next run read ablation, shuffled-memory control, and capacity sweep before considering further scaling.


### Vocabulary-matched copy/lookup V3

Candidate B achieved 24/24 train exact match and 20/24 OOD exact match (83.33%) across seeds 17/29/43. Per-seed OOD was 6/8, 8/8, and 6/8. Mean CPU time was 4.10 seconds/seed (~1.88× Candidate A). Because train and OOD share the same target-byte vocabulary and prefix vocabulary, this measures generalization to held-out prefix/symbol combinations rather than unseen byte IDs. The result is promising evidence for the memory candidate on this specific task; replication with more seeds, permutations, and parameter-matched GRU/MLP controls is still required.


### Twelve-seed compositional copy replication

Across 12 seed/permutation splits, Candidate B achieved 96/96 train exact match and 83/96 OOD exact match (86.46%), versus Candidate A's 37/96 (38.54%). B outperformed A in all 12 paired splits. Mean CPU time was 2.26 seconds/seed (~1.61× A). This is stronger evidence that external memory helps on this specific compositional copy task; broader tasks and parameter-matched controls remain necessary.


### Five-seed parameter-matched controls

Candidate B achieved 120/120 train exact match and 106/120 OOD exact match (88.33%) across five initialization seeds × three data permutations. It exceeded Candidate A (59/120, 49.17%) by 39.17 percentage points and the parameter-matched causal MLP (63/120, 52.50%) by 35.83 points. B won 12, tied 2, and lost 1 of 15 matched cells against A; against MLP it won 13 and tied 2. Mean runtime was 2.84 seconds/cell, about 1.64× A. This strengthens the evidence for B on the narrow synthetic copy/lookup pairing task, not for general reasoning or long-context retrieval. The sparse GRU control did not pass the train-fit gate (43/120 train exact), so its 0/120 OOD result is inconclusive.
