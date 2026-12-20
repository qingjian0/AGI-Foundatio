# ANC-Omega mainline integration and promotion gates

## Canonical implementation

- `src/agi_ai/anc_omega.py`: grouped exact tanh recurrence, explicit recurrent
  state, two causal memory traces, tied byte embeddings, residual feed-forward
  blocks, and activation checkpointing.
- `scripts/train_agi_100m_linear_attention.py`: manifest-selected production
  trainer for ANC and the original ELU+1 baseline, shared corpus release gate,
  checkpoint/evaluation path, distinct ANC checkpoint contract.
- `scripts/anc_certified_scan.py`: independent numerical oracle for the same
  recurrent operator. Its floating-point estimates are not directed-rounding
  certificates. The adjoint bound assumes a fixed upstream gradient; it is not
  yet an end-to-end training gradient certificate.

The current ANC memory baseline adds fast (decay 0.90) and slow (decay 0.99)
exponential traces of each layer's recurrent state. Their fixed output gains
are 0.25 and 0.10. The traces are explicit in `ANCOmegaState`, survive
streaming and activation-checkpoint chunk boundaries, and add no trainable
parameters; persistent runtime state rises from 8,128 to 24,384 FP32 elements
per sequence. This is a fixed-timescale memory baseline, not associative
retrieval, selective writing, or evidence of long-context capability. The
serial recurrence remains the reference; the tree VJP receives the combined
upstream gradient through ordinary autograd. A dedicated test checks exact EMA
updates, chunk equivalence, and gradients.

The phase-one ANC candidate has 99,807,776 analytic parameters. A meta-device
instantiation, exact serial PyTorch recurrence, gradients, causal/streaming
contracts, and checkpoint replay passed
[CI 50600365404](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50600365404).
The accompanying tiny document control used one seed, 768 processed bytes per
arm, and 7,552/7,560 parameters; it is a pipeline check, not pretraining evidence
or a model promotion decision. A later [full-size CPU smoke](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50600884506) actually allocated and updated all 99,807,776 parameters (8 real document byte tokens, one AdamW step, 0.667 s, peak process RSS 2,175,612 KiB). Held-out BPB worsened from 7.887 to 16.774; this is evidence of successful execution and inadequate one-step tiny-batch training quality, not a promotion. The formal 100M model is not pretrained.
The Kaggle entry defaults to ANC and pins the tested integrated trainer at b6a5234. It remains blocked by pending source approvals and missing formal release; the legacy evaluator cannot load ANC and must not report invented scores.

## Research intake

Existing research scripts remain evidence, not separate promoted architectures.
Merge a candidate by implementing a backend/ablation under the single model
interface, preserving generation and training contracts. No promotion based
solely on synthetic probes. In particular:

| Research family | Candidate references in this branch | Integration route |
| --- | --- | --- |
| recurrence & adjoints | `native_affine_scan.py`, `native_triangular_adjoint.py`, `native_joint_adjoint.py`, `native_gated_block_scan.py`, `anc_certified_scan.py` | same recurrence, serial oracle then optional parallel backend; compare logits, loss and all gradients |
| memory & addressing | `native_delta_memory.py`, `native_gated_delta_v2.py`, `native_rls_memory.py`, `native_retrieval_lm.py`, `native_uncertainty_lm.py` | explicit memory ablation with equal state/parameter/token budgets |
| context & state carry | `native_streaming_core.py`, `native_uncertainty_stream.py`, `native_stream_loss.py`, `native_stream_checkpoint.py` | streaming state, chunk loss/grad parity, no detach across training chunks |
| depth & reasoning | `native_adaptive_depth.py`, `native_omega_core.py`, `native_recursive_reason.py` | only after the static-depth model is competitive; exact depth/FLOP cost |
| throughput & scaling | `native_fla_backend.py`, `native_gated_dispatch_bench.py`, `native_scale_plan.py` | shared backend API and matched GPU profiles |
| evaluation | `native_corpus_tournament.py`, `native_mqar_compete.py`, `native_optimizer_compete.py` | reproducible evaluation suite with held-out corpus and fixed budgets |

These references are a migration map, not a claim that all legacy findings were
audited or reproduced.

## Prior-art and falsifiable next technical hypothesis

- [ParaRNN, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/57d8ebf4c2f050a6485f370d47656a9e-Abstract-Conference.html):
  structured nonlinear recurrence training through Newton reductions; reported
  LSTM/GRU speedups do not transfer automatically to ANC.
- [Why Are Linear RNNs More Parallelizable? ICML 2026](https://proceedings.mlr.press/v306/merrill26a.html):
  complexity-theoretic barriers for general nonlinear recurrence; use bounded
  group structure and exact fallback, not unconditional log-depth claims.
- [Kimi Linear](https://arxiv.org/abs/2510.26692):
  chunkwise delta memory, a baseline and candidate mechanism for long-context
  retention rather than evidence for ANC.

A fixed row-sum cap rho < 1 bounds the influence of an initial-state
perturbation after k steps by rho^k in the infinity norm (for the same inputs).
This is a stability design, not evidence of unlimited useful context. The
long-memory hypothesis is to pair the structured nonlinear core with a
separately ablated delta memory; compare against the core alone and strong
KDA/GDN/Transformer baselines.

## Promotion order

1. Same HEAD includes strict evidence-bound corpus release validation and
   exact-byte UTF-8 corpus construction; source evidence and approval must be
   real, not fabricated. Keep source review pending until completion.
2. Train on the approved formal release with matched token budgets, held-out
   data, seeds, parameter budgets, and separate architecture reports.
3. Preserve exact serial behavior as the reference for the PyTorch parallel
   backend. Test end-to-end CE parameter gradients, including changing upstream
   gradients, and fallback. Test d=1,2,4,8,16 across sequence lengths.
4. Measure actual GPU kernels: tokens/sec, peak allocated bytes, decode state
   bytes, numerical deviation, Newton iterations, fallback frequency. Include
   optimized strong baselines with measured hardware and precision.
5. Integrate memory, routing and adaptive depth individually, retaining only
   validated improvements on held-out loss and task accuracy.

Do not infer general intelligence, long-context accuracy or accelerator
throughput from the 100M parameter manifest or CPU microbenchmarks.


## ANC-native evidence and persistent routing status (2026-12-20)

The current optional inference-time evidence stack is now integrated in layers:

1. `ANCEvidenceBank` stores original byte spans and ANC-native semantic addresses, with raw-span replay through the same model. Semantic-only scoring is the default; the fast-minus-slow residual address remains an explicit ablation because the matched three-seed synthetic address sweep did not show consistent benefit from dynamic weighting.
2. `ANCEvidenceIVFIndex` adds packed INT4 spherical IVF, block-bounded decoding, deterministic streaming Top-K, and certificate-guided adaptive probing. The certificate is exact relative to the packed INT4 codebook, not original FP32 keys or semantic relevance.
3. `ANCPersistentTraversal` adds a caller-owned per-conversation cursor and bounded centroid-neighbour routing with global re-anchoring. Global IVF-4 remains the default; persistent local K2 is an opt-in research route.

Evidence boundaries:
- The trained address diagnostic uses a 7,552-parameter ANC model and synthetic byte records, not 100M pretraining or natural-language retrieval.
- The corrected packed-IVF scale study measured 6.17× compression at 100K × 32D and 6.38× at 1M × 32D. Fixed IVF-4 matched exhaustive packed Top-1 on the 96 sampled queries, but target Top-1 at 1M was 35.4%; address quality remains a bottleneck.
- The persistent cursor pilot used synthetic clustered vectors. It reduced median routing latency about 39–42% with K2, while lowering packed-oracle agreement by 0.78–1.56 percentage points and worsening P95. It is not a universal retrieval improvement.
- These results do not establish long-context language accuracy, multi-hop reasoning, or AGI.

The full-model gradient-parity gate first passed on the 7,552-parameter CPU fixture (runs [50619192329](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50619192329) and [50619184651](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50619184651)). It has now passed on the actual 99,807,776-parameter manifest in [run 50619723742](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50619723742): batch 1, sequence length 8, token-varying cross-entropy weights and recurrent/fast/slow final-state losses. Serial-forward tree VJP had global gradient relative L2 error 4.17e-7; Newton-forward tree VJP had 4/4 layers accepted and global gradient relative L2 error 6.63e-7. The complete report is `docs/research/ANC-100M-FULL-SIZE-GRADIENT-PARITY-2026-12-20.md`. This is a full-parameter short-sequence correctness result, not pretraining, long-context parity, or throughput improvement. Exact serial PyTorch remains the production reference until longer-sequence parity and real-hardware speed/memory gains are measured. The Newton state estimate and NumPy adjoint experiment are not directed-rounding end-to-end training certificates.

The formal 99,807,776-parameter ANC candidate is still not pretrained. Full-size CPU smoke evidence is a single tiny update, and the formal corpus release remains gated on the source-review approvals recorded by the data pipeline. Retrieval infrastructure does not substitute for real-corpus training.


## External learning-rate pilot (2026-12-20)

A three-seed matched CPU study on the full 99,807,776-parameter ANC model compared AdamW learning rates 3e-4 and 3e-5 for 16 updates at sequence length 32 (512 processed byte tokens per arm). Mean development BPB moved from 8.4755 initially to 5.8511 at 3e-4 and 5.7589 at 3e-5. Mean independent holdout BPB moved from 8.4432 to 6.0044 and 5.4310 respectively; 3e-5 improved holdout on all three seeds. This supports testing a smaller initial learning rate in a larger sweep, not locking a production schedule. Full protocol: `docs/research/ANC-100M-EXTERNAL-LR-PILOT-2026-12-20.md`.


## External learning-rate pilot (2026-12-20)

A three-seed matched CPU study on the full 99,807,776-parameter ANC model compared AdamW learning rates 3e-4 and 3e-5 for 16 updates at sequence length 32 (512 processed byte tokens per arm). Mean development BPB moved from 8.4755 initially to 5.8511 at 3e-4 and 5.7589 at 3e-5. Mean independent holdout BPB moved from 8.4432 to 6.0044 and 5.4310 respectively; 3e-5 improved holdout on all three seeds. This supports testing a smaller initial learning rate in a larger sweep, not locking a production schedule. Full protocol: `docs/research/ANC-100M-EXTERNAL-LR-PILOT-2026-12-20.md`.
