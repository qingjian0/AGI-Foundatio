# Architecture family adapters

This directory-level module exposes ten executable causal language-model reference
families through `build_architecture_model(config)`:

- Transformer MHA
- Transformer GQA/MQA
- Local/sliding-window attention
- Positive-feature linear attention
- Input-dependent diagonal state-space recurrence
- RWKV-like time-mix recurrence
- Exponential-decay retention
- GRU/LSTM recurrence
- Attention/state-space hybrid
- Learned-slot memory augmentation

These are compact, research-oriented reference adapters. They are not optimized
kernels and are not asserted to be exact reproductions of every published
architecture. The current 10M candidate manifest uses analytical template
parameter estimates; each instantiated adapter must be audited with
`audit_torch_model` before parameter-matched comparisons. Runtime, cache,
FLOPs, and quality claims require separate measurements.

Example:

```python
from agi_ai.architecture_models import build_architecture_model
from agi_ai.architecture_search import audit_torch_model

model = build_architecture_model(candidate_config)
print(audit_torch_model(model, candidate_id="candidate-001"))
```
