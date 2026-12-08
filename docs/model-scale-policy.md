# Model Scale Policy: 0.1B Foundation and 1B Extended

**Decision:** The primary model-size roadmap uses a 0.1B Foundation model and a 1B Extended model.

## 1. Canonical size definitions

| Stage | Target | Exact scalar count | Meaning |
|---|---:|---:|---|
| Foundation | 0.1B | 100,000,000 | First full-scale baseline |
| Extended | 1B | 1,000,000,000 | Ten-times-larger capacity tier |

Here, B means decimal billion (10^9). These are target counts of unique trainable model parameters, not disk size, optimizer-state size, FLOPs, or active parameters per token. The implementation must report both total unique trainable parameters and, where applicable, active parameters per forward pass.

## 2. Role of the existing 129,600-parameter work

The existing Candidate A and Candidate B code is retained as a micro-prototype tier:

- 129,600 = 0.0001296B = 0.01296% of the 0.1B target.
- It is useful for testing recurrence, memory mechanics, parameter accounting, and experimental tooling.
- It is not the 0.1B Foundation model, and results at this scale do not establish that the same architecture will work at 0.1B or 1B.
- Preserve the prototype and its historical experiment records; do not silently relabel its parameter count.

## 3. Parameter accounting contract

Count every unique trainable scalar in the model, including embeddings, recurrent and feed-forward weights, biases, normalization parameters, learned initial states, gates, adapters, routing, memory, modality encoders, and prediction heads.

A shared tensor is counted once only when all consumers use the same underlying trainable storage. Copies, frozen pretrained assets, external models, tokenizer parameters, and remote services must be disclosed separately; they must not be hidden inside the claimed model budget. Optimizer moments, gradients, activations, KV/cache state, and runtime memory are not model parameters.

For each release candidate, publish:
- exact unique trainable parameter count and per-component breakdown;
- architecture/configuration and parameter-registry artifact;
- active-parameter count if conditional execution is used;
- training tokens/examples, data provenance, compute, optimizer, seeds, and checkpoint lineage;
- inference FLOPs, memory, latency, and throughput on named hardware.

The target should be exact where the architecture is designed around a fixed budget. If a practical implementation differs, state the actual count and deviation; never round an implementation into compliance.

## 4. Promotion gates

### Foundation 0.1B

Do not call the 0.1B model implemented until all of the following exist:
1. A complete architecture and machine-readable parameter registry.
2. An automated audit proving the unique trainable scalar count.
3. A local, reproducible end-to-end training and checkpoint-resume path.
4. Training/evaluation splits that prevent leakage and include held-out compositions and domains.
5. Multiple-seed results, uncertainty, matched baselines, and component ablations.
6. Tests for learning, memory, compositional reasoning, causal intervention, planning, uncertainty, language grounding, and continual adaptation.
7. Resource measurements on explicitly named hardware.

### Extended 1B

The 1B tier must not be a blind parameter multiplication. Before promotion:
1. Identify measured 0.1B bottlenecks that additional capacity could plausibly address.
2. State hypotheses about which components scale and why.
3. Compare 1B against 0.1B with controlled data and compute budgets, plus a separately reported scale-up regime if useful.
4. Test whether gains generalize to held-out task families and domains.
5. Include scaling ablations so improvements are not incorrectly attributed to parameter count when they arise from more data, compute, or tuning.

## 5. Capability is not parameter count

The 0.1B and 1B labels specify engineering scale targets only. Neither parameter count, fluent output, benchmark score, passing tests, nor a trained checkpoint alone demonstrates AGI. Generality requires robust transfer to genuinely held-out domains, adaptation to changing mechanisms, calibrated uncertainty, and reproducible independent evaluation.

## 6. Immediate implementation sequence

1. Preserve and baseline the 129,600-parameter prototypes.
2. Specify the 0.1B architecture by explicit components and parameter allocation.
3. Build the parameter registry and exact-count tests before large-scale training.
4. Implement and validate the 0.1B training/evaluation pipeline.
5. Run controlled experiments and publish evidence before designing the 1B expansion.
6. Allocate the 1B budget based on observed bottlenecks, not arbitrary width multipliers.
