# ANC-100M full-size production trainer smoke

Date: 2026-12-20

## Purpose

Exercise the actual manifest-selected ANC-Omega production trainer at its locked 99,807,776-parameter size, including corpus sampling, forward/backward, finite-gradient checks, gradient clipping, AdamW update, checkpoint serialization, and independent validation/test evaluation.

## Reproduction

The dedicated GitHub Actions workflow is:

    .github/workflows/anc-omega-production-training-smoke.yml

It runs test_full_size_anc_production_trainer_checkpoint_smoke under the opt-in ANC_FULL_SIZE_SMOKE=1 environment.

## Fixture and acceptance boundary

- Model manifest: experiments/architecture-search/agi-100m-anc-omega-reference-v1.json.
- Model size: 99,807,776 trainable parameters.
- Device: CPU, one thread.
- Input: deterministic synthetic byte file, split by the same 90/5/5 mmap corpus sampler as the production trainer.
- Optimization: one AdamW update, batch 1, sequence length 8, processed-token budget 8.
- Checkpoint: persisted full model plus optimizer and RNG state; report checks its existence and size.
- Validation/test: one independent batch each, eight scored byte tokens per split.
- The source-release validator is replaced only inside this isolated pytest fixture. The report must identify training_release_status=synthetic_test_fixture and formal_training_run=false.

This is a production-code-path smoke test only. It is not a formal corpus release, pretraining run, convergence result, model-quality claim, or AGI capability result.

## Research context

ParaRNN (ICLR 2026) demonstrates that structured nonlinear recurrent models can be trained with Newton iterations and parallel reductions, reporting up to 665x speedup on its custom ParaGRU/ParaLSTM implementations. Those results do not transfer automatically to ANC; ANC's own serial/tree/Newton parity and hardware throughput must be measured directly:
- https://openreview.net/forum?id=mX8b64iUaa
- https://machinelearning.apple.com/research/large-scale-rnns

The current ANC serial implementation remains the numerical reference. The experimental tree/Newton backend is not promoted as faster until matched hardware benchmarks establish end-to-end speed and memory gains.
