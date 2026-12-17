# Top-30 fusion component budget audit v1

**Status:** F0/F1/F2 parameter inventories and the joint F1/F2 language-model path are implemented. A paired F0/F1 training runner, checkpoint hashing, and F2 checkpoint-reuse verification are now implemented with one-step integration tests wired into CI. The full three-seed training run and matched capability evaluation remain pending. No fusion variant is promoted.

## 1. Fixed parameter budget

The component target is 129,600 trainable parameters with ±5% tolerance:

- Lower bound: 123,120
- Upper bound: 136,080

HIE-005 at width 92 is the F0 baseline with 132,848 trainable parameters.

## 2. Fact-Slot Retriever

Module: `src/agi_ai/fact_slot_retriever.py`

The shared byte-level query/fact-key encoder and routing head have this exact PyTorch inventory at embedding dimension 32 and GRU hidden dimension 32:

| Component | Parameters |
|---|---:|
| Byte embedding (256 × 32) | 8,192 |
| Bidirectional GRU | 12,672 |
| LayerNorm (64 scale + 64 bias) | 128 |
| Similarity logit scale | 1 |
| Answerable/unknown route MLP | 65 |
| **Total** | **21,058** |

The same encoder processes query keys and stored fact keys. One slot corresponds to one fact. The pointer-copy primitive gathers exact raw UTF-8 bytes from a validated half-open source span and adds zero trainable parameters.

## 3. F0/F1/F2 component budget

The HIE-005 compiler formula at width (w) is:

\[
P_{\mathrm{HIE}}(w) = 10w^2 + 524w
\]

| Variant | HIE width | HIE params | Fact-Slot Retriever | Pointer-copy params | Total | Target deviation |
|---|---:|---:|---:|---:|---:|---:|
| F0 — HIE-005 baseline | 92 | 132,848 | 0 | 0 | **132,848** | +2.51% |
| F1 — HIE + fact-slot localization | 80 | 105,920 | 21,058 | 0 | **126,978** | −2.02% |
| F2 — F1 + exact source-byte copy | 80 | 105,920 | 21,058 | 0 | **126,978** | −2.02% |

All three variants fit the 123,120–136,080 target band. F1/F2 are each within 5% of F0 (4.42% parameter difference).

F2's pointer-copy operation is parameter-free: the learned retriever selects a fact slot, then a deterministic span gather copies that slot's original UTF-8 value bytes. This separates learned localization from exact copying.

## 4. Implemented integration

The current implementation is in `src/agi_ai/fact_slot_fusion.py`.

- Canonical prompt parsing records query keys, fact keys, raw UTF-8 value spans, value byte IDs, and answer-marker positions.
- The wrapper checks that side metadata exactly matches the prompt bytes, including query keys, fact keys, and source value bytes.
- F1/F2 share a learned Fact-Slot Retriever and a joint forward path.
- Retrieved value vectors are formed from the language model's byte embeddings and injected at the final byte of the answer marker **before** the causal language-model core. This allows retrieved context to influence subsequent autoregressive positions.
- Joint-loss tests verify finite, non-zero gradients reach both the retriever and the language model.
- F1 exposes autoregressive next-byte generation.
- F2 can copy the exact source value span selected by the model; its indexed-output mode emits the slot pointer and copied UTF-8 bytes. Unknown routes use the configured abstention output.
- The executable budget audit checks component sums against the instantiated joint model's actual trainable parameter count.

Relevant tests: `tests/test_fact_slot_fusion.py`, `tests/test_fact_slot_retriever.py`, `tests/test_top30_fusion_budget.py`, `tests/test_top30_fusion_training.py`, and `tests/test_evaluate_top30_fusion_checkpoint.py`.

## 5. Matched F0/F1/F2 training design

F1 and F2 have the same trainable modules and identical `forward()` behavior. The `variant` setting changes inference behavior: F1 autoregressively generates answer bytes, while F2 copies the value span selected by the same learned retriever. Therefore, train one F1 checkpoint per seed and load that exact state into an F2 instance for paired decoding evaluation. A separate F2 optimization run would duplicate the same parameter graph and introduce avoidable training noise.

Per seed:

1. Train F0 (HIE-005 width 92) and F1 (HIE-005 width 80 + Fact-Slot Retriever) on the same generated suite, manifest, sample order, update count, batch size, and optimizer settings.
2. F0 uses the causal language-model target loss. F1 uses the causal language-model loss plus slot cross-entropy on answerable rows and answerability BCE on all rows. Keep the loss weights fixed and report each component separately.
3. Save F1 initialization, sampler, per-step loss components, final state, and training-trace hashes.
4. Instantiate F2 and load the exact F1 state dict with strict key matching. Evaluate F1 autoregressive decoding and F2 source-span copying against the same examples and thresholds.
5. Compare F0 vs F1 as a combined architecture-plus-auxiliary-supervision treatment; compare F1 vs F2 as a decoding-policy ablation using identical learned weights.

This distinction matters: F0 vs F1 is not a pure architecture-only comparison because F1 receives explicit slot and answerability supervision. A follow-up ablation should remove or vary those auxiliary loss terms to measure their contribution.

All metadata supplied to F1/F2 must be derived from the prompt's own canonical bytes. Gold slot indices and answerability labels are training targets only; they must never enter model inputs or evaluation-time metadata.

## 6. Remaining validation gates

Still required:

1. Execute the full F0/F1 training run for seeds 17, 29, and 43; F2 reuses the corresponding F1 checkpoint and is not trained separately.
2. Record initialization, sampler, loss, final-weight, and training-trace hashes for every seed.
3. Evaluate localization accuracy separately from answerability routing and exact value generation/copy.
4. Report answerable EM, unknown EM, raw and threshold-gated EM, balanced accuracy, false-accept and false-unknown rates, AUROC/AUPRC, byte accuracy, latency, and paired confidence intervals.
5. Include no-retrieval, shuffled-slot/value, and always-UNKNOWN controls to test whether gains come from correct key/value binding rather than extra context or abstention.
6. Run held-out natural Chinese, English, code, and math evaluations after the synthetic mechanism test passes.

The Top-30 V2 matched run `49860559329` evaluates HIE-005, EPI-005, and TRA-010 base candidates; it does **not** train or evaluate F1/F2. Its aggregate artifact is separate from the fusion experiment.

## 7. Claim boundary

The parameter audit establishes parameter-count feasibility. The forward, gradient, and generation tests establish software-path integration. Neither establishes retrieval accuracy, language capability, or architecture superiority. F1/F2 remain untrained end-to-end and unpromoted.

## 8. Reproducibility

Run:

```bash
python scripts/audit_top30_fusion_budgets.py --output artifacts/top30/fusion-budget-audit-v1.json
python -m pytest tests/test_fact_slot_retriever.py tests/test_fact_slot_fusion.py tests/test_top30_fusion_budget.py -q
```

CI: `.github/workflows/top30-implementation-census.yml` runs the budget audit with the implementation census and uploads the machine-readable report.


## 9. Paired checkpoint evaluation and delivery status

Evaluator: `scripts/evaluate_top30_fusion_checkpoint.py`.

- Loads the same trained F1 state dict into F1 and F2 and verifies the state hash.
- Calibrates the answerability threshold using validation only.
- Evaluates validation and all five OOD splits: assignment, key-ID, key-prefix, unseen-value, and alternate-format.
- Reports raw/gated exact match, answerable/unknown exact match, slot localization accuracy, routing confusion counts, false-accept/false-unknown rates, and per-example paired predictions.
- Uses a 12-byte generation cap, which covers the benchmark's pointer-plus-value answer format.
- Gold target indices and answerability labels are used only for scoring, never supplied as inference metadata.

The implementation census workflow runs full three-seed F0/F1 training on qualifying pushes after the smoke/test job succeeds. It then evaluates F1 and F2 on all held-out splits and uploads the checkpoints and JSON reports. The separate `.github/workflows/top30-fusion-training.yml` remains a manually configurable workflow-dispatch entry point.

CI record: run `49966325723` completed successfully with 65 tests passing, including the one-step F0/F1 training and exact F2 checkpoint-reuse smoke test. The newer end-to-end OOD evaluator smoke test is included in the latest CI path and awaits its own completed run.

The full three-seed training and OOD metrics are still pending. No architecture is promoted until those measured results and paired confidence intervals are reviewed.
