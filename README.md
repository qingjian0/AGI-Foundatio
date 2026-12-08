# AGI-Foundatio

Research program for a native, general-purpose intelligence architecture, developed from falsifiable hypotheses and reproducible experiments.

## Objective

Build toward an intelligence system that can learn from experience, form and revise internal representations, reason causally and logically, plan, use language, transfer knowledge across domains, maintain memory, and improve through controlled self-experimentation.

The target is local-first execution. Intelligence, latency, throughput, memory use, energy, and robustness are measured separately. No architecture, parameter count, or fluent output is treated as evidence of AGI by itself.

## Version ladder

| Version | Role | Release rule |
|---|---|---|
| **Foundation** | Exactly 129,600 trainable scalar parameters; complete-core research baseline | Parameter audit, executable training path, and capability tests pass |
| **Extended** | Expand capacity and/or computational operators where Foundation has demonstrated bottlenecks | Improvements survive matched-budget and ablation tests |
| **General** | Cross-domain learning, transfer, continual adaptation, and autonomous task acquisition | Held-out domains and task families pass preregistered thresholds |
| **Complete** | Integrated system with robust learning, reasoning, planning, language, memory, and self-improvement | Independent, reproducible evaluation; no single benchmark substitutes for generality |

The 129,600 figure is the exact trainable-parameter budget of Foundation, not a claim about model weights already trained or an arbitrary target to fill.

## Non-negotiable research rules

1. Count every trainable scalar, including embeddings, biases, normalization parameters, learned initial states, adapters, and auxiliary heads. Frozen constants are reported separately.
2. A parameter is counted once if it is genuinely shared; aliases and tensor views do not create extra parameters. Conversely, sharing must be real in the forward and backward passes.
3. No hidden trainable parameters in tokenizers, optimizers, external services, pretrained models, or runtime dependencies.
4. Distinguish a design hypothesis, a runnable implementation, a trained checkpoint, a passing test, and demonstrated capability.
5. Use held-out compositions, domains, environments, causal interventions, counterfactuals, and mechanism shifts. Include simple baselines, parameter-matched baselines, ablations, multiple seeds, and uncertainty.
6. Never claim AGI, general intelligence, or parity with another system from unit tests or a narrow synthetic task.

## Foundation candidate

A shared 360 × 360 recurrent parameter bank is an initial hypothesis because it gives exactly 129,600 scalar values without inventing arbitrary module quotas. It is **not yet an accepted architecture**. The research must determine whether multiple cognitive operations can use genuinely shared parameters while retaining sufficient specialization, stable learning, and useful language interfaces.

The Foundation design must account for the complete cognitive loop: perception/input encoding, state representation, concept and relation formation, composition, logic, causal/world modelling, temporal processing, memory, planning/action selection, metacognition, learning/update, and language input/output. These capabilities may be implemented as shared operations rather than isolated parameter silos, but none may be omitted from the specification or evaluation.

See [Foundation 129,600 specification](docs/foundation-129600.md) for the parameter-accounting contract and initial falsification program.

## Repository status

This repository is newly initialized. The 129,600-parameter architecture is a research hypothesis under specification; no trained Foundation model or AGI capability is claimed yet.
