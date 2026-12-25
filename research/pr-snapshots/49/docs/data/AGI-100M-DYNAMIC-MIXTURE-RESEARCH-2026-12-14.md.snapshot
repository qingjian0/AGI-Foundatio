# AGI-100M dynamic mixture research and implementation decision — 2026-12-14

## Decision

A fixed mix is a prior, not a universal optimum. Keep the current 2B-token category distribution as the initial prior and supply-planning target. Select the training-time mixture through matched-token proxy experiments and held-out multi-domain evaluation. First integrate a deterministic semi-dynamic sampler; then add proxy-trajectory prediction and online updates.

The scheduler currently in the repository is a deterministic heuristic that emits category weights. It is not yet a dynamic training system: the pretraining loop reads one token tensor and samples random windows uniformly from it.

## 1. Current research evidence

| Method | Mechanism | Evidence and project implication |
|---|---|---|
| DoReMi (2023) | Reference-model domain losses and group-DRO derive domain weights for a static target run. | Keep as a static/adaptive baseline. It does not provide multi-stage target training by itself. |
| RegMix (2025) | Small proxy models train on randomized mixtures; a regressor predicts target validation loss from mixture features. | Strong candidate-mixture baseline, but endpoint-only prediction discards the learning trajectory. |
| MDE (ACL 2025) | Domain expert models provide cross-entropy features to improve mixture prediction. | Reported on decoder-only Transformers from 70M to 10B parameters, so it is especially relevant to a 100M target. Measure expert cost on this corpus. |
| RegMix-D (Findings IJCNLP-AACL 2026, November) | Fit a predictor to proxy loss trajectories; generate an offline schedule or update online using the target model's observed validation state. | The paper reports gains across 13 downstream tasks for a 1B target on 25B Pile tokens; 128 proxies surpassed static RegMix in that setting. Most direct precedent for dynamic schedules, but its core objective uses one target-domain validation loss. |
| TiKMiX (ACL 2026, July) | Periodic group-influence estimates drive semi-dynamic mixture updates. | The paper reports 80% lower compute overhead than RegMix and about 2% average gain across nine downstream benchmarks. This is a good low-overhead comparator. |
| Apple repetition-aware mixture scaling (August 2026) | Model the marginal value of repeated scarce target data and generic-data regularization. | Across more than 2,000 runs, some scarce corpora tolerated 15–20 reuses in the studied settings. The optimal repetition count depended on dataset size, model size, and compute; do not import 15–20 as a universal project cap. |
| Apple Mix, Don't Tune (October 2026) | Compare auxiliary high-resource language mixing with hyperparameter tuning in data-constrained language training. | About 1,000 runs across 150M–1.43B parameters (Arabic target, English auxiliary). The paper reports mixing often helped more and target-language validation loss understated its value. Keep auxiliary-language candidates and evaluate beyond one language loss. |

Primary sources:

- RegMix-D: https://aclanthology.org/2026.findings-aacl.84/
- TiKMiX: https://aclanthology.org/2026.acl-long.261/
- MDE: https://aclanthology.org/2025.acl-long.1564/
- 2026 data-mixture survey: https://aclanthology.org/2026.findings-eacl.15/
- Apple repetition-aware mixture scaling: https://machinelearning.apple.com/research/scaling-laws-mixture-pretraining
- Apple bilingual mixing: https://machinelearning.apple.com/research/mix-dont-tune

## 2. Evidence boundaries

1. No published result establishes one universal Chinese/English/code/math ratio for every 100M model. The optimum depends on the objective, source inventory, tokenizer, token budget, architecture, and evaluation suite.
2. Results at 1B/25B or larger do not transfer unchanged to 100M/2B. Treat them as method evidence, not as a numeric recipe.
3. Repeated exposure can help when data is scarce, but marginal value declines. Track unique eligible tokens, sampled tokens, and source-level exposure separately.
4. A pooled validation loss can hide regressions in a small domain. Use a vector of fixed per-category validation losses plus capability evaluations.
5. Mixture optimization cannot override source-rights, privacy, contamination, split, or human-audit gates.

## 3. Repository implementation audit

### Existing implementation

The current candidate prior in configs/mixture/agi-100m-v1.json is:

- Chinese general 32% (640M)
- English general 18% (360M)
- math and logic 10% (200M)
- code 12% (240M)
- science and technology 10% (200M)
- books and encyclopedia 8% (160M)
- education and tutorials 5% (100M)
- other languages 5% (100M)

scripts/dynamic_mixture_scheduler.py converts a quota snapshot and optional category quality / validation-loss signals into normalized category weights. Its output hashes its inputs. Unit tests cover deterministic normalization, deficit/overfill direction, feedback, and invalid inputs. src/agi_ai/token_storage.py already supports memory-mapped raw-int32 files, which can support category-specific shards.

### Critical integration gap

scripts/pretrain_lm100m.py still accepts one --tokens file. sample_batch() samples random context windows uniformly from that tensor. There is no category manifest, weighted source/shard selection, per-category exposure counter, category-specific validation vector, or sampler RNG state stored in the checkpoint. The generated weights therefore do not yet alter actual training batches.

### Formula clarification

The code first forms urgency u = 1 + s × sqrt(deficit), with a divisor for overfilled categories. It then applies an outer interpolation 1 + s × (u - 1) before quality and validation-loss factors. For a deficit-only category, the resulting multiplier is 1 + s² × sqrt(deficit), not 1 + s × sqrt(deficit). The published v1 table matches the current code, but the policy prose does not make this second damping step explicit. Keep this behavior as the heuristic-v1 baseline and add exact numeric tests before changing it.

### Snapshot provenance mismatch

corpus/mixture/quota-gap-snapshot-49121354289.v1.json cites acquisition run 49121354289 and artifact 16680290683. The later canonical 11-shard expansion used by the corrected human-audit run is run 49206377731, artifact 16714964372, digest sha256:f891afd98e4845ebe58f5fc1e93eb3ad38800a220a64258c243b405fc6d407c8. Reconcile the snapshot's source-run/artifact fields and rerun its audit before treating it as the production mixture input. Matching token totals alone do not resolve provenance.

## 4. Recommended controller for 100M / 2B tokens

Use four layers.

### A. Admissible data supply

For every source and category, count eligible unique tokens after train-only selection, rights review, privacy filtering, contamination screening, exact/near deduplication, and pinned SentencePiece recount. Track unique eligible tokens, sampled tokens, effective exposure, source ID, dataset revision, license-review status, shard hash, split, and category confidence.

The optimizer can allocate only among eligible sources and within an explicit repeat policy. Public dataset metadata is not equivalent to source approval.

### B. Prior and candidate set

Keep [32, 18, 10, 12, 10, 8, 5, 5] as the first prior, not a claimed optimum. Generate controlled candidates around it: unchanged prior, deficit-focused, quality-focused after human labels exist, Chinese/English transfer variants with capability floors, and a small number of deliberately different mixes for learning domain interactions. All candidates use the same total token budget and comparable eligible data.

### C. Semi-dynamic first, trajectory predictor next

First integrate a TiKMiX-style periodic controller. At pre-registered switch points, evaluate the target model on fixed per-domain validation sets and update the next interval's weights subject to category floors, eligible-token supply, exposure caps, and bounded update size.

In parallel, collect proxy trajectories and fit a RegMix-D-style predictor. Inputs should include progress, current mixture, current per-domain validation state, and candidate next-interval weights; targets should include next-interval per-domain validation losses and a pre-registered multi-domain objective. Prefer online queries conditioned on the target model's observed state over recursively rolling forward a proxy-only schedule.

Five switch points are a reasonable starting ablation because RegMix-D reports a five-switch default and finds a single switch weaker in its tested setting. The exact locations remain an experiment parameter, not a universal constant.

### D. Multi-objective evaluation

Use fixed category-specific held-out sets. Normalize each domain against its own fixed baseline; raw losses across languages and domains are not directly interchangeable.

A candidate objective for experiments is:

J_t(w) = sum_i a_i z_i,t+1(w) + gamma max_i z_i,t+1(w) + lambda KL(w || w_t)

Here z_i is normalized validation deterioration (larger is worse), a_i are pre-registered domain priorities, the max term penalizes a severe domain regression, and KL discourages abrupt mixture changes. This is a proposed project objective, not a result established by the cited papers. Tune all coefficients and constraints through matched-token experiments.

## 5. Engineering sequence

| Priority | Work | Acceptance evidence |
|---|---|---|
| P0 | Reconcile quota snapshot provenance; regenerate after merged curation, global dedup, and tokenizer recount. | Run, artifact, digest, tokenizer hash, and category token totals agree. |
| P1 | Add a category/source manifest and deterministic weighted sampler over memory-mapped raw-int32 shards. | Fixed seed reproduces batches; measured category frequencies match configured weights within tolerance. |
| P2 | Checkpoint sampler RNG, current weights, per-category sampled-token counts, and exposure counters. | Resume reproduces the uninterrupted batch sequence. |
| P3 | Add per-category held-out evaluation and a fixed capability scorecard. | Each switch point emits the full validation vector and fixed manifest/sample IDs. |
| P4 | Add periodic constrained updates with hard source eligibility, floors, supply caps, repeat caps, and a maximum update size. | Tests prove no blocked source is sampled and every update remains within constraints. |
| P5 | Collect matched-token proxy trajectories; compare static, heuristic-v1, semi-dynamic, and trajectory-predicted schedules. | Multi-seed report with domain metrics, aggregate task score, confidence intervals, and actual compute overhead. |

## 6. Experiment acceptance

Hold tokenizer, architecture, total tokens, optimizer schedule, validation documents, data eligibility manifest, and seed set constant. Compare:

1. Static prior.
2. Current heuristic-v1, after provenance correction.
3. Periodic semi-dynamic controller.
4. RegMix-D-style trajectory predictor.

Promote a dynamic method only when its multi-seed aggregate improves on the static prior without unacceptable regression in Chinese, English, math, code, science, or multilingual capability. Report per-domain results, uncertainty, and compute overhead. A scheduler unit test or a single training seed is not evidence that a method is best.

## 7. Current decision

- Keep the 2B quota table as a planning prior.
- Keep the existing scheduler as heuristic-v1.
- Do not label the current implementation RegMix-D, TiKMiX, or a training-integrated dynamic sampler.
- Build the category-aware sampler and per-category evaluation before claiming dynamic training.
- Reconcile snapshot provenance before producing an official dynamic mix.
- Preserve source rights, privacy, contamination, human-label, and global-dedup gates.

This document is an engineering decision record. It does not certify the corpus as release-ready and does not report a full 2B-token pretraining result.


## 8. Acquisition deficit is not training utility

A quota gap measures how far the available corpus inventory is below a planning target. It does not measure how much the next token from that category improves the model. Keep these signals separate:

- Acquisition planner: use quota deficits to decide which categories need more eligible data.
- Training-mixture optimizer: use proxy marginal gains, per-domain validation trajectories, downstream capability metrics, quality labels, and repeat-aware exposure.
- Sampler: enforce eligible-source supply, category floors, maximum repeats/exposures, and bounded updates.

This distinction matters in the current provisional snapshot. Applying the v1 middle-phase weights to a 2B-token run gives the following nominal exposure multipliers if all current category tokens were eligible and unique:

| Category | Middle mix | Planned training tokens | Current inventory | Nominal exposure multiplier |
|---|---:|---:|---:|---:|
| Chinese general | 35.47% | 709.4M | 79.81M | 8.89x |
| English general | 19.38% | 387.6M | 108.54M | 3.57x |
| Math and logic | 5.54% | 110.8M | 531.13M | 0.21x |
| Code | 12.02% | 240.4M | 153.99M | 1.56x |
| Science and technology | 10.87% | 217.4M | 49.14M | 4.42x |
| Books and encyclopedia | 8.17% | 163.4M | 90.23M | 1.81x |
| Education and tutorials | 3.98% | 79.6M | 104.88M | 0.76x |
| Other languages | 4.56% | 91.2M | 89.91M | 1.01x |

These are planning ratios, not measured epochs. The input counts are from the provisional quota snapshot; source rights remain pending, combined global dedup and privacy review may reduce usable inventory, and the v1 middle-phase plan is not the final training schedule. Actual repetition could therefore be higher.

The consequence is important: the current deficit boost can increase repeat exposure for exactly the categories with the least available unique data. Keep heuristic-v1 as a baseline for comparison, but do not promote it as the final controller until repeat-aware sampling and per-domain validation are implemented.
