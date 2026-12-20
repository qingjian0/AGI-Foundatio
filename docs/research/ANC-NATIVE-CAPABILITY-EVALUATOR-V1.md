# ANC native model capability evaluator v1

Date: 2026-12-20

## Purpose

Unify the existing byte-native cognitive and synthetic long-context evaluator with the ANC-Omega training checkpoint format. The evaluator supports Foundation A/B, four matched 100M family references, and the canonical ANC-Omega architecture manifest.

## ANC checkpoint interface

Example invocation after a real ANC trainer run:

    python scripts/evaluate_native_model_capabilities.py \
      --model anc_omega \
      --anc-model-manifest experiments/architecture-search/agi-100m-anc-omega-reference-v1.json \
      --checkpoint agi-100m-run/seed-17-checkpoint.pt \
      --checkpoint-provenance <training-report-or-actions-run-url> \
      --device cuda --threads 2 --seed 17 \
      --examples-per-task 16 \
      --context-lengths 256,512,1024,2048,4096,8192 \
      --evidence-positions 0.05,0.50,0.95 \
      --long-context-repetitions 3 \
      --output artifacts/native-capability/anc-omega-seed-17.json

The ANC path reads `model_state_dict` from the shared trainer checkpoint and strictly loads it into the model constructed from the pinned ANC architecture manifest. The manifest's 2,048-byte value is recorded as training context, not a hard runtime limit: recurrent ANC can process longer inputs, but those rows are explicitly labeled extrapolation.

Checkpoint and manifest SHA-256 are streamed in bounded chunks. The loader uses PyTorch's weights-only checkpoint reader. Reports include wall time, process peak RSS, CUDA allocated/reserved peak memory, checkpoint hash, manifest hash, synthetic task hashes, model parameter count and per-task metrics.

## Current task suite and interpretation

The shared benchmark includes deterministic synthetic causal intervention, compositional rules, delayed retrieval, grid planning and selective-unknown tasks plus synthetic single-fact retrieval at multiple byte positions. Metrics include sequence exact match, token accuracy, mean NLL, multiclass Brier score and token ECE.

These are diagnostics, not natural-language capability evidence or AGI evidence. A nominal context window does not establish effective long-context reasoning. The real-text AMA-Bench path is separate and must be connected in a later model-in-the-loop evaluation slice; it should report answer accuracy, evidence grounding and abstention separately from this synthetic diagnostic.

## Test coverage

The CPU CI constructs a 7,552-parameter ANC fixture from the canonical architecture manifest, saves a trainer-compatible `model_state_dict` checkpoint, strictly reloads it through the evaluator, scores all five task families, evaluates 256/512-byte contexts as extrapolation from a 32-byte fixture training context, verifies hashes and writes the report. This is an integration test, not a full-size trained checkpoint evaluation.

## Research source

The evaluator was adapted from the earlier native-model capability work in PR #55. That prior archived-checkpoint experiment evaluated a 129,600-parameter synthetic copy-lookup model and obtained 0/40 exact match on both base and held-out task suites, demonstrating narrow-task transfer failure rather than broad capability. The evaluator preserves that negative-result separation and includes ANC through its actual shared training implementation.

Promotion requires separate, matched-budget, multi-seed and independently held-out results; synthetic score improvements alone do not promote the model.