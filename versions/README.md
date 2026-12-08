# Version contract

The repository maintains four cumulative research releases. A later version extends the evidence and capability contract; it does not silently rewrite an earlier frozen release.

| Version | Release name | Scope | Promotion gate |
|---|---|---|---|
| V1.0 | Basic | Exactly 129,600 unique trainable scalar parameters; runnable local baseline and complete parameter audit | Exact count, gradient coverage, reproducible training path, baseline capability suite |
| V2.0 | Extended | Add experimentally justified cognitive operators, memory, causal/world modelling, composition, active learning, and multimodal pathways | Each addition has a declared budget, ablation, matched baseline, and measurable gain |
| V3.0 | General | Cross-domain transfer, continual learning, autonomous task acquisition, robust planning, and adaptation to unseen mechanisms | Preregistered held-out domains/task families and multi-seed replication |
| V4.0 | Complete | Integrated perception, representation, reasoning, language, memory, planning, action, metacognition, and controlled self-improvement | Independent reproducible evaluation across capability families and resource constraints |

## Version semantics

- V1.0's 129,600 is a hard count of trainable scalar model parameters, not a corpus size, number of hyperparameters, number of configuration entries, or proof of capability.
- A tensor registry lists unique trainable tensors and their scalar counts. It does not create 129,600 artificial names for individual scalar positions.
- Model weights are learned values produced by training. Hyperparameters configure model construction or the training process. Training examples belong to corpora. Architecture and objective definitions are specifications/code.
- V1.0 candidate A and candidate B are alternatives with separate exact 129,600 budgets. Their counts must never be added together.
- Version promotion requires evidence. More parameters or more modules alone do not qualify.
- Keep each release's specification, code reference, data manifest, training configuration, checkpoints, and evaluation results traceable to immutable commits.

## Release states

Use `proposed`, `candidate`, `validated`, and `frozen`. A specification is not an implementation; an implementation is not a trained checkpoint; a passing test is not evidence of general intelligence.
