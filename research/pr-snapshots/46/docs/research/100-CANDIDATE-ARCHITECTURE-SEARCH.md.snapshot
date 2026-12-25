# 100-Candidate Architecture Search Protocol

**Status:** blueprint generator and search protocol; candidates are not yet 100 implemented/trainable models.  
**Current baseline:** A and B are implemented 129,600-parameter byte-level recurrent candidates. Their tested retrieval recipes have not achieved non-zero full-sequence exact match.  
**Goal:** create a reproducible, resource-bounded search over 100 distinct architecture blueprints, then implement only candidates that pass static and micro-task gates.

## 1. Search-space design

Represent the search space with orthogonal factors rather than arbitrary names:

- **Backbone:** Transformer, recurrent, state-space, convolutional/linear sequence, hybrid.
- **Memory:** none, recurrent state, FIFO episodic, associative key/value, hierarchical, retrieval index.
- **Compute policy:** fixed depth, recurrent refinement, gated update, adaptive depth, sparse experts.
- **Attention policy:** full, local, linear, chunked, none (where the backbone permits it).
- **Read/write policy:** no memory, append-only, gated write, content-addressed read, retrieve-then-generate.

A candidate is a typed configuration with compatibility constraints. Retrieval indexes require retrievers; sparse experts require expert-capable backbones; attention policies are not applied to pure recurrent baselines. Invalid combinations are rejected before implementation.

The initial allocation is stratified across ten families:

| Family | Count |
|---|---:|
| Transformer variants | 15 |
| Recurrent networks | 12 |
| External episodic memory | 12 |
| Hierarchical memory | 10 |
| Retrieval-augmented models | 10 |
| State-space models | 10 |
| Iterative reasoning | 10 |
| Gated/dynamic computation | 8 |
| Mixture of experts | 7 |
| Hybrid combinations | 6 |
| **Total** | **100** |

This is a coverage-oriented portfolio, not a claim that these are the 100 globally best architectures. Later rounds should reserve exploration capacity for novelty to reduce premature convergence.

## 2. Candidate generation and identity

- Generate exactly 100 unique JSON blueprints from a versioned catalog and fixed seed.
- Each blueprint records factors, compatibility validation, parameter target, implementation status, and hypothesis.
- Candidate IDs are stable within catalog version; changing factor definitions increments the catalog version.
- The generator must not label a blueprint implemented, trainable, or evaluated.
- Current lifecycle is `blueprint_only`; implementation and measured performance are separate lifecycle states.

## 3. Multi-fidelity screening

| Gate | Candidates | Work | Promotion condition |
|---|---:|---|---|
| G0 static | 100 | schema, compatibility, parameter formula, dependency and shape audit | valid, unique, implementable |
| G1 micro | up to 100 | forward/backward, finite-gradient check, tiny copy/lookup overfit | optimizer path passes and exact-match improves |
| G2 task | 30 | memory, distractor, composition, short OOD suite | full-answer success, not token loss alone |
| G3 robust | 10 | at least five seeds, longer contexts, interference and ablations | repeatable improvement over matched controls |
| G4 integration | 3 | broader reasoning/planning/transfer and continual-learning tests | Pareto advantage with regression checks |
| G5 promotion | 1 or more | scale through 1M/10M, then 97.632M target | capability and compute evidence supports promotion |

Gates are successive resource ceilings, not a requirement to spend the same budget on every candidate. Failed candidates retain their reports and failure reasons.

## 4. Fair comparison contract

At the 129,600-parameter screening tier:
- Match trainable scalar count exactly where practical; otherwise report the deviation and do not call it parameter-matched.
- Separately report non-parametric memory/index bytes, active parameters per token, FLOPs, optimizer state, peak memory, wall-clock and throughput.
- Use the same task instances, split hashes, token/byte exposure, optimizer updates, batch size, optimizer search budget, decoding cap and seed list.
- Use at least five seeds for promotion claims. Fewer-seed runs are exploratory.
- Primary metric: free-running exact match or environment success. Secondary metrics: OOD success, calibration, forgetting, latency and throughput. Loss and teacher-forced token accuracy are diagnostics only.
- Compare against a standard Transformer, GRU, MLP/copy baseline, A/B historical candidates, and task oracle. The oracle is an upper-bound validity check, not a learned-model competitor.

## 5. Critical diagnostic order

Before implementing the full portfolio:
1. Prove a tiny deterministic copy/lookup example can be overfit end-to-end.
2. Verify input/target alignment, teacher-forcing shift, autoregressive stop condition, and exact-match scorer.
3. Establish parameter-matched MLP and GRU baselines.
4. Run B memory ablations: no-read, shuffled memory, capacity sweep and write-policy sweep.
5. Only then spend compute on broad architecture screening.

This order distinguishes architecture limitations from data, objective, optimizer, or decoder defects.

## 6. Selection policy

Do not rank candidates by a single weighted score before measurements are stable. Use a Pareto frontier across:
- in-distribution exact match,
- OOD exact match,
- long-context/interference robustness,
- continual-learning retention,
- inference latency,
- active FLOPs and memory footprint.

Promote a candidate only if it beats a relevant matched baseline on a preregistered primary metric and survives ablation. Report confidence intervals and per-seed results; preserve negative results.

## 7. Current status and next implementation

- A/B: implemented historical baselines; neither is promoted on current retrieval evidence.
- C-J and remaining search families: hypotheses/blueprints, not completed models.
- The 100-candidate generator creates reproducible blueprints only; it does not claim to instantiate 100 networks.
- Implemented: deterministic short-string copy train/OOD generator, A/B probe runner, and tests for disjoint payload sequences over a shared byte alphabet. The probe reports loss plus train/OOD exact match; no learned copy result is claimed until an actual run is inspected.
- Queued: six 200-step runs (A/B × seeds 17/29/43), with per-run reports and checkpoints.
- Four-example/200-step probe: both A and B scored 0/12 exact match on train and OOD across three seeds. Literal outputs showed collapse to a repeated string or empty output.
- Single-example/500-step probe: both A and B memorized 3/3 training samples but scored 0/3 on OOD. This validates single-prompt memorization, not the copy rule.
- Next gate: deterministic single-thread CPU rerun of four-example overfit at 1000 steps, then parameter-matched MLP/GRU controls.

 
## Checked-in candidate manifest

The generated seed-20261210 portfolio is checked in at `configs/architecture_search/candidates.v1.json`. It contains exactly 100 unique candidate IDs and unique family/factor configurations. Regenerate it with:

```bash
python scripts/generate_architecture_candidates.py --seed 20261210 --output configs/architecture_search/candidates.v1.json
```

The checked-in JSON is a reproducible search manifest, not a set of instantiated networks or measured model results.


## 8. G0 static audit — first execution

The G0 audit is implemented in `scripts/audit_architecture_candidates.py`. It validates all 100 catalog entries and separately checks whether each has enough concrete implementation metadata to instantiate and count a network.

- Catalog integrity: 100/100 pass (unique IDs/configurations and exact family allocation).
- Family factor schema: 100/100 pass against the current family-level factor contract.
- Concrete implementation specifications: 0/100 complete.
- Exact trainable parameter counts verified: 0/100.
- Family-specific topology gaps are enumerated per candidate (e.g. transformer depth/width/head/FFN dimensions; recurrent cell/state dimensions; memory capacities and key/value widths; SSM state/scan dimensions; MoE expert/router dimensions; hybrid component interfaces).
- Disposition: `catalog_valid_but_implementation_specs_incomplete`.

The catalog is structurally valid, but profile labels such as `width_profile`, `depth_profile`, and `context_profile` do not define exact tensor shapes or compute graphs. The 129,600 value is a screening target, not a verified parameter count. No candidate may enter parameter-matched G1 until concrete topology schemas and parameter formulas are added.

Run the audit with:

```bash
python scripts/audit_architecture_candidates.py --output artifacts/architecture_search/g0-static-audit.v1.json
```


## 9. G0 graph compiler and parameter formulas

Added `scripts/compile_architecture_candidates.py`. It deterministically compiles every catalog blueprint into a family-specific graph specification: byte input/output contract, width, depth, context, module dimensions, residual/norm/activation policy, runtime-state accounting, and a versioned parameter formula.

Important accounting boundaries:

- Trainable parameter count includes declared embedding/output tensors and family modules.
- MoE reports total parameters separately from per-token active parameters.
- Episodic and hierarchical memory slots, plus retrieval indexes, are runtime state and are not silently counted as trainable weights.
- The compiler emits `formula_counted_not_instantiated`; it does not claim that 100 PyTorch modules have been built or trained.
- The 129,600 budget remains a target. The compiler reports exact formula counts and a ±20% budget band rather than forcing every design to an artificial equal count.

Run:

```bash
python scripts/compile_architecture_candidates.py --output artifacts/architecture_search/compiled-candidates.g0.json
```

The next G0 gate is independent verification of formula counts against instantiated modules, then hardware-independent shape/forward tests before G1 training.


## 10. G0 parameter-budget calibration — measured formula results

The first profile-only compile showed that width profiles alone were not a fair parameter budget: only 12/100 candidates fell within ±20% of 129,600 (range 20,512–314,760; mean 73,251).

The compiler now searches hidden widths in multiples of four from 16 through 512, minimizing absolute formula-count error against the common 129,600 target. The original width profile is retained as a tie-breaker, while family topology, depth, context, routing, memory policy, and hybrid composition remain distinct.

Archived workflow artifact `architecture-g0-compiled-100` for the calibrated run reports:
- 100/100 candidates formula-compiled.
- Formula parameter range: 122,460–139,568; mean 129,190.
- 100/100 within ±20%; 97/100 within ±5%; 100/100 within ±10%.
- Selected hidden widths: 40–156.
- All entries remain `formula_counted_not_instantiated`; no real PyTorch parameter totals have been measured yet.

The ±10% condition is the current G0 formula-budget gate. The next gate is to instantiate modules from these graph specifications and compare `sum(p.numel())` against the formula count, with per-family forward/backward and finite-gradient checks before any G1 task training.


## 11. G0 PyTorch instantiation audit — exact parameter parity

All 100 compiled candidate specifications now instantiate as executable PyTorch modules across all 10 architecture families. The audited portfolio was run through an 8-token, batch-2 forward pass and backward pass for every candidate.

Verified by the CI artifact `architecture-instantiation-audit-100`:
- Instantiated candidates: 100/100.
- Exact formula-to-`sum(p.numel())` matches: 100/100.
- Parameter-count delta: minimum 0, maximum 0.
- Forward output: `[2, 8, 256]` for every candidate; all values finite.
- Gradient tensors: all present and finite for every trainable tensor.
- External episodic/hierarchical memory is registered as runtime buffers and excluded from trainable parameters.
- Family allocation remains Transformer 15, recurrent 12, episodic memory 12, hierarchical memory 10, retrieval augmented 10, state-space 10, iterative reasoning 10, dynamic compute 8, MoE 7, hybrid 6.

This closes the G0 formula-vs-instantiation parity gate. It does not establish training quality or OOD generalization. Next: standardized G1 task training across all 100 instantiated candidates, with compute, memory, latency, and accuracy measured under matched budgets.
