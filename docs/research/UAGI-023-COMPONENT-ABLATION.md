# UAGI-023 — Reversible component-ablation diagnostic

**Status:** implementation added; CI validation pending.  
**Input:** trained model state in each UAGI-018 seed run; examples are scored without optimizer updates.

## Interventions

Measure mean teacher-forced target NLL on the same training examples under:
1. Baseline full model.
2. Input embedding output zeroed through a temporary forward hook.
3. Recurrent transition parameters zeroed temporarily (both low-rank factors for Candidate A; recurrent matrix for Candidate B).
4. Episodic memory read path zeroed for Candidate B. Candidate A records this intervention as not applicable.

All parameter interventions are restored in a finally block; no intervention is persisted into the checkpoint. Model train/eval mode is also restored.

## Interpretation

A large positive delta-NLL means the evaluated loss depends on the ablated pathway under this specific task and prompt distribution. A near-zero delta means the pathway's removal had little measured effect in this setup. Neither result alone proves semantic reasoning or identifies all interactions. Ablations are single-component interventions; interactions require factorial follow-up.

The report is a diagnostic, not an architecture selection or AGI claim.
