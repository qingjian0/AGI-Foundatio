# UAGI-022 — Hidden-state and input-sensitivity diagnostic

**Status:** implementation added; CI validation pending.  
**Integration:** runs on the trained model at the end of every UAGI-018 seed run, including the UAGI-020 fit/transfer gate.

## Measurements

For the full training prompt set:
- Pairwise final hidden-state RMS and cosine distance.
- Pairwise Jensen–Shannon divergence between next-byte distributions.
- Mean hidden-state norm and next-byte entropy.

For three representative prompts, same-length ASCII substitutions are applied near 25%, 50%, and 75% of the prompt. The diagnostic measures the resulting final-state RMS change and next-byte distribution JS divergence. This probes position-dependent sensitivity without changing sequence length or retraining the model.

## Interpretation

- Low state separation and low output divergence across distinct prompts are consistent with representation collapse or an insensitive readout.
- High state separation but low output divergence is consistent with information being present in the final state but not expressed by the next-byte distribution.
- Low state change under controlled edits suggests weak propagation of those edits to the final state.
- High perturbation sensitivity alone is not semantic understanding; token-level changes can also cause it.

This diagnostic does not uniquely identify a causal mechanism. Follow-up ablations must separately intervene on recurrent state, memory retrieval, and the tied embedding/readout. It does not establish AGI capability.


## First trained-run observations (Actions run #231)

Two seeds per candidate were inspected from the UAGI-018 report:
- Candidate A: pairwise final-state RMS distance 0.662–0.935; pairwise next-byte JS divergence about 0.0205–0.0215. Controlled character edits changed state by RMS 0.0041–0.0094, while output JS remained about 3.1e-7–4.6e-6.
- Candidate B: pairwise final-state RMS distance about 3.5e-5–6.5e-5; pairwise output JS was numerically indistinguishable from zero. Controlled edits changed state by about 1.0e-6 and output JS remained around 1e-8.

Both candidates scored 0% train and OOD exact match. A's state is prompt-dependent across distinct examples, but output sensitivity to small same-length edits is very weak. B exhibits near-identical final states and output distributions across prompts. This suggests different failure signatures, not successful task learning.

The JS implementation now clamps tiny negative floating-point roundoff to zero; mathematically JS divergence is non-negative.


## Training-objective cross-check from the same artifact

The UAGI-018 run also shows why target NLL must not be interpreted as task success:
- Candidate A final train target NLL was 4.50 (seed 17) and 5.52 (seed 29), with very large and unstable pre-clipping gradient norms.
- Candidate B final train target NLL was about 2.65 for both seeds, and its training loss fell from about 5.5–5.7 to 2.43–2.65. Despite this, train and OOD exact match remained 0%, while final states were nearly identical across prompts.

Candidate B therefore learned something about the target-byte distribution or output prior, but the available measurements do not show that it learned prompt-conditioned task decisions. UAGI-023 component ablations are intended to test which pathway supports the low target NLL. A separate target-prior control is required before attributing the loss reduction to task-relevant learning.
