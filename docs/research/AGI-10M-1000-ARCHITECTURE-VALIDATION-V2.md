# AGI-10M 1000 Architecture Validation — refreshed mainline

**Branch:** `research/agi-10m-1000-architecture-v2`  
**Base:** current repository `main` at refresh time.  
**Status (2026-12-17):** 1,000-candidate registry imported; three exact-10M reference prototypes retained; one Transformer-family candidate compiler, one diagonal-SSM reference compiler, and one RWKV-inspired matrix-state reference compiler implemented. Transformer, SSM, and RWKV family compiler smoke tests passed in clean GitHub Actions runs; no candidate-specific matched-budget training run has been completed.

## 1. Mainline refresh

The earlier 1,000-candidate branch was 397 commits behind current `main`. This branch is based on current main, which contains the exact 129,600-parameter Foundation Candidate A/B implementations and the task-conditioned training/evaluation harness.

The earlier architecture-search implementation branch contains a separate 100-candidate compiler/module stack. It is not silently treated as the current mainline implementation.

## 2. Candidate registry

The imported registry contains 1,000 candidate specifications across 25 families:
- 600 established-architecture candidates;
- 200 theoretical architecture candidates;
- 200 original architecture hypotheses.

The registry is a research search space. A candidate ID or factor signature is not proof of a runnable neural architecture.

## 3. Exact 10M reference prototypes

Three exact-budget reference models are implemented in `src/agi_ai/scale10m.py`. These establish three 10M implementation baselines; they do not implement all 40 factor variants in their corresponding registry families.

### R10 — low-rank recurrent model

- Byte embedding/output table: 256 × 2,500 = 640,000
- Recurrent down projection: 1,872 × 2,500 = 4,680,000
- Recurrent up projection: 2,500 × 1,872 = 4,680,000
- **Total: exactly 10,000,000 trainable parameters**

### M10 — full-rank recurrent model with episodic state retrieval

- Byte embedding/output table: 256 × 2,500 = 640,000
- Full-rank recurrent transition: 2,500 × 2,500 = 6,250,000
- Query projection: 622 × 2,500 = 1,555,000
- Key projection: 622 × 2,500 = 1,555,000
- **Total: exactly 10,000,000 trainable parameters**

The episodic memory buffer is runtime state and is not included in trainable parameter count. Both models tie the input embedding and output projection through the same parameter storage.

### T10 — one-block causal Transformer decoder

- Byte embedding/output table: 256 × 711 = 182,016
- Input/output RMS scale vectors: 2 × 711 = 1,422
- QKV projection: 3 × 711 × 711 + 3 × 711 = 1,518,696
- Attention output projection: 711 × 711 + 711 = 506,232
- Two affine RMS pre-norms: 4 × 711 = 2,844
- FFN up projection: 711 × 5,473 + 5,473 = 3,896,776
- FFN down projection: 5,473 × 711 + 711 = 3,892,014
- **Total: exactly 10,000,000 trainable parameters**

T10 uses three attention heads of dimension 237, rotary encoding over 236 dimensions per head, causal masking, a single Transformer block, and tied byte input/output weights. The wide FFN is the exact-budget solution for this one-block reference; it is not presented as an optimal shape.

## 4. Coverage truth table

- Exact-10M reference prototypes: 3.
- Candidate families with a reference prototype: Transformer, recurrent, and memory-augmented.
- Family-specific candidate compiler implementations added: Transformer (`F10-TRF-026`), SSM (`F10-SSM-001`), and RWKV (`F10-RWKV-003`).
- Candidate-specific runtime smoke confirmed by CI: **3** (Transformer, SSM, and RWKV).
- The other 997 registry entries remain specifications requiring candidate-specific compilation and runtime-factor validation.
- The other 22 families do not yet have a corresponding 10M reference prototype.

The coverage report distinguishes reference-family coverage from candidate-level implementation. This prevents the 40 recurrent or memory-memory candidate specifications from being misreported as 40 implemented variants.

Run:
```bash
python scripts/audit_agi_10m_registry.py
pytest -q tests/test_scale10m.py tests/test_agi_10m_registry.py
```

## 5. Validation gates

1. Registry integrity: 1,000 unique IDs and runtime signatures, 25 families, correct provenance allocation.
2. Exact parameter audit: R10, M10, and T10 each equal 10,000,000 trainable scalars.
3. Runtime audit: forward shapes, finite outputs, gradients for every trainable tensor, and streaming-state equivalence.
4. Training pilot: one optimizer update, then matched short training for R10/M10 using the same data, seeds, optimizer, and token budget.
5. Candidate compilation: instantiate each of the 1,000 factor configurations; report exact parameter count, active parameters, runtime memory, and unsupported mechanisms.
6. Capability evaluation: language modeling, delayed recall, causal intervention, compositional generalization, planning, error correction, and cross-task transfer.
7. Family expansion: implement remaining established families before claiming broad coverage of the portfolio.

## 6. Promotion rule

No architecture is ranked as a winner until it is implemented, parameter-audited, trained, and evaluated under matched conditions. Synthetic benchmark results are retained per task and do not alone establish general intelligence.

## 7. Immediate next milestone

Freeze the matched-data/tokenizer policy, optimizer, token budget, seed schedule, and held-out task suite; then run controlled training pilots across the three exact-10M references and the Transformer/SSM/RWKV family candidates. Keep throughput, convergence, and held-out capability results separate; preserve the Foundation mainline and its exact 129,600-parameter baseline.


## 8. First state-space family compiler

Candidate `F10-SSM-001` uses the declared `s4_like` label, `chunked_sequential`, state dimension 32, convolution kernel 4, fixed-dt parameterization, depth 3, and context 8192.

The implementation is explicitly a **diagonal recurrent SSM reference design**. It is not an exact S4, S5, or Mamba reproduction. Unsupported variants, scan algorithms, and dt parameterizations are rejected rather than silently translated.

The solver selects width 1244. Formula and instantiated PyTorch parameters agree at **10,001,760** (+0.0176%). Forward/backward, finite gradients, and causal-prefix tests passed in the clean validation runs listed below.

## 9. Registry and CI repair record

- `92501c883a69368104f23daf7ada1fa7469db66c`: registry generator applies execution, family, and candidate overrides declared in the schema.
- `a3fbdfc224dadd235f7b62cd3062ab8da4219ad1`: SSM unsupported-factor validation reports all unsupported axes deterministically.
- The registry JSON was regenerated from the schema and passed the deterministic `--check` gate.
- The registry contains 1,000 candidates / 25 families / 40 candidates per family. Only three candidate rows have confirmed family compilers; the remaining 997 rows remain specifications.
- Pull request #47 remains Draft and unmerged.

## 10. Third family compiler: RWKV-inspired matrix-state reference

Candidate `F10-RWKV-003` is configured with `time_decay`, `squared_relu_mlp`, `input_conditioned` decay, head size 96, and depth 6. This is a custom RWKV-inspired research variant, not an exact RWKV-4/5/6/7 reproduction.

The solver chooses hidden width 384, four heads of width 96, and channel width 794. Formula and instantiated PyTorch parameters agree at **10,001,820** (+0.0182%). The recurrent state has 225,792 float32 values, or **903,168 bytes per sequence**.

The extended validation passed:
- Parameter formula equals instantiated parameters.
- Forward/backward, finite gradients, and causal-prefix invariance.
- Full-sequence vs. chunked streaming equivalence.
- Explicit initial-state reset and batch-isolation behavior.
- Input-conditioned decay remains finite and strictly within (0, 1) under the float32 clamp interval [-5, 3].
- 128-token long-run logits and recurrent state remain finite.
- CPU smoke benchmark reports throughput, process peak RSS, and recurrent-state bytes.

## 11. Combined clean CI checkpoint (2026-12-17)

The original compiler smoke and the extended RWKV validation passed on commit `a270bc9417d224393f5e2c77d2c1f1d112420d42`.

| Candidate | Trainable parameters | Error from 10M | Compiler/runtime |
|---|---:|---:|---|
| `F10-TRF-026` | 10,019,460 | +0.1946% | Passed |
| `F10-SSM-001` | 10,001,760 | +0.0176% | Passed |
| `F10-RWKV-003` | 10,001,820 | +0.0182% | Extended validation passed |

Three latest Actions runs are green:
- Architecture Push: `50020387122` — passed.
- Architecture PR: `50020396138` — passed.
- Foundation PR: `50020396027` — passed; full suite reports **63 passed**, Foundation candidate smoke training and cognitive-task smoke training passed, multi-seed orchestrator smoke passed, and Ruff passed.

RWKV CPU benchmark (batch 1, sequence length 24, two measured iterations):
- Push run `50020387122`: 352.09 tokens/s, elapsed 0.1363 s, process peak RSS 465,641,472 bytes.
- Architecture PR run `50020396138`: 203.10 tokens/s, elapsed 0.2363 s, process peak RSS 458,817,536 bytes.
- Recurrent state: 903,168 bytes per sequence (float32).

RSS is process-wide and includes the Python interpreter and model. The very short CPU benchmark varies with runner load; it is a smoke measurement, not a controlled comparison or an architecture ranking.

**Candidate-specific AGI-10M matched-budget training runs remain 0.** CI has now completed a one-step training-path smoke for each of the six candidates (4 target bytes per candidate); this validates the common trainer adapter, not learning quality. Foundation CI smoke training is not an AGI-10M matched-budget training result. No architecture winner is declared.


## 12. Matched-training system and six-candidate execution smoke

- Added `scripts/train_agi_10m_candidate.py`: read-only mmap byte corpus, deterministic 90/5/5 split, shared AdamW/schedule/gradient clipping, exact token-budget enforcement, SHA-256 provenance, validation/test bits-per-byte, checkpoint and JSON report.
- Added `scripts/run_agi_10m_matched_matrix.py`: sequential six-candidate × three-seed orchestrator; checks identical corpus SHA-256 and exact token counts before writing the aggregate summary.
- Added `tests/test_agi_10m_training_protocol.py` and `docs/research/AGI-10M-MATCHED-TRAINING-PROTOCOL-V1.md`.
- The CI dry-run and actual one-step train smoke passed for all six candidates on commit `2da0885d8dc57856e6dd19390cc0215c236a6b4e`.
- Clean workflows: Push `50022720820`, Architecture PR `50022729825`, Foundation PR `50022729861`.
- Foundation suite: **68 passed**; Ruff: **All checks passed**.
- One-step smoke budget: 4 target bytes per candidate, batch 1, sequence 4, one AdamW update, one validation batch and one test batch. This uses temporary synthetic CI data.
- Default research pilot: 262,144 target bytes per candidate per seed; three seeds; six candidates; 4,718,592 total target bytes; sequential execution.
- **Formal AGI-10M matched-budget training runs remain 0.** The corpus path and full research data must be provided to run the 18-run pilot. The CI smoke does not measure learning quality or establish an architecture winner.


## 13. Latest training-path, initialization, and corpus checkpoint (2026-12-17)

**Latest validated commit:** `b43fd328d0bcc1435af2e445f5ec1e7931a55823`  
**PR #47:** open, Draft, unmerged.  
**Branch comparison:** 93 commits ahead of `main`, 0 behind.

### 13.1 Six-candidate one-step training-path gate

The shared trainer completed one optimizer update for all six candidates using the same synthetic CI byte fixture, with one validation and one test batch per candidate. The smoke budget was deliberately tiny: 4 target bytes, batch size 1, sequence length 4, one step. It checks model adapters, finite loss/gradients, checkpoint/report generation, and output calibration. It is not a learning-quality benchmark.

| Candidate | Initial train loss (nats/byte) | Initial logits std | Max absolute logit |
|---|---:|---:|---:|
| R10 | 5.5567 | 0.1128 | 1.0539 |
| M10 | 5.7596 | 0.2566 | 5.2252 |
| T10 | 6.0611 | 0.5377 | 1.9916 |
| F10-TRF-026 | 6.0639 | 0.5975 | 1.9621 |
| F10-SSM-001 | 5.8956 | 0.7544 | 6.0166 |
| F10-RWKV-003 | 5.3265 | 0.3719 | 1.5747 |

The CI gate requires finite loss, loss below 8 nats/byte, and maximum absolute logit below 8 for all six smoke reports. The dedicated training-protocol test also checks the same initialization and calibration envelope.

### 13.2 Tied-embedding scale correction

The first one-step smoke exposed an output-scale issue in T10 and the family Transformer: their outer input RMSNorm expanded the small tied embedding vectors to unit RMS before the residual stream, allowing the current-token embedding to dominate tied output logits. The diagnostic smoke measured initial losses of 13.5681 and 15.0846 nats/byte respectively.

The corrected path preserves the initialized byte-embedding scale after outer normalization:
- tied byte embedding initialization: normal distribution, standard deviation 0.02;
- Transformer outer input-normalized embedding is multiplied by 0.02 before entering the residual stream;
- attention and feed-forward pre-norms continue to normalize their own sublayer inputs;
- tied output projection remains shared and unchanged.

After correction, T10 and F10-TRF-026 smoke losses fell to 6.0611 and 6.0639 nats/byte, with maximum absolute logits below 2.0. This is a stable initialization/adapter gate, not evidence of trained model quality.

### 13.3 Corpus source audit correction

The source audit is recorded in `docs/research/AGI-CORPUS-SOURCE-AUDIT-V1.md`:
- FineWeb2 Mandarin uses `cmn_Hani`; FineWeb2 Cantonese uses `yue_Hani`. The former Simplified/Traditional labels were incorrect.
- FineWeb English is sourced from `HuggingFaceFW/fineweb`, default config; English is not assigned to a non-existent FineWeb2 `eng_Latn` config.
- The long-tail selector excludes Mandarin, Cantonese, and English config prefixes to avoid category duplication.
- Chinese remains 700M bytes (35%), English 400M (20%), and total corpus target remains 2B bytes.

The source registry has 18 entries, 14 active source allocations, and **0 approved source entries**. The plan is pinned to public upstream revisions and card metadata, but no source has been exported, no corpus has been assembled, and no 2B-byte training corpus exists yet. Source approval and actual acquisition remain separate gates.

### 13.4 Clean CI checkpoint

All three workflows passed for commit `b43fd328d0bcc1435af2e445f5ec1e7931a55823`:
- Architecture Push: `50050445056` — success.
- Architecture PR: `50050454997` — success.
- Foundation PR: `50050454975` — success.

### 13.5 Current evidence boundary

- 3 exact-10M reference models exist.
- 3 family compilers exist (Transformer, diagonal SSM reference, RWKV-inspired reference).
- All 6 candidates pass one-step training-path and initial-logit calibration smoke.
- The 1,000-candidate registry remains 1,000 specifications, not 1,000 compiled models.
- **Formal matched-token-budget AGI-10M training runs: 0.**
- No architecture winner is declared. The 4-byte smoke is not a model benchmark and cannot establish language competence, reasoning, memory, causal discovery, tool use, autonomous exploration, or general intelligence.


## 14. Next family candidate selected: causal linear attention

The next candidate selected from the family-native registry is `F10-LIN-019`: ELU+1 feature map, feature dimension 384, additive key/value accumulation, no positional encoding, depth 3, context 2048. The recurrence maintains a key/value matrix and key-normalization vector per layer.

The design-level integer budget solution is hidden width 677 and FFN width 1,354:
- Estimated formula count: **10,000,917** (+0.00917%).
- Estimated recurrent state: 781,056 float32 values, or **3,124,224 bytes per sequence**.
- Reference design: `docs/research/AGI-10M-LINEAR-ATTENTION-FAMILY-DESIGN-V1.md`.

**Evidence boundary:** this is a selected design and algebraic budget calculation only. No linear-attention compiler, instantiated model, runtime test, or training run has been committed. The executable family count remains 3 until the implementation and CI gates pass. The selected design follows the ELU+1 causal linear-attention recurrence in Katharopoulos et al. (ICML 2020); it is not an exact RetNet, GLA, or DeltaNet reproduction.


## 15. F10-LIN-019 implementation and CI validation (2026-12-17)

This section supersedes the Section 14 design-only status.

- The fourth executable family compiler is now committed: standalone ELU+1 causal linear attention in `src/agi_ai/linear_attention_family.py`.
- Compiler and report entry point: `scripts/compile_agi_10m_linear_attention_candidates.py`.
- Runtime regression suite: `tests/test_agi_10m_linear_attention_compiler.py`.
- Candidate parameter formula equals instantiated PyTorch trainable tensors: **10,000,917** parameters, width 677, feature dimension 384, FFN width 1,354, depth 3.
- Recurrent state: 781,056 float32 values / **3,124,224 bytes per sequence**.
- CI run **50053114131** passed. The linear-attention compiler report confirms all 45 trainable tensors receive finite gradients; full/chunked stream equivalence, causal-prefix invariance, state reset, batch isolation, and long-sequence finite-state checks all passed.
- The same workflow completed one optimizer update for each of the seven candidates. For F10-LIN-019, this used seed 17 and only 4 target bytes; initial loss was **5.8286219 nats/byte**, maximum absolute logit **1.7396600**, and measured smoke throughput **38.42 target bytes/s** on the CI runner. These are initialization/adapter-smoke observations, not training-quality measurements.
- The default pilot matrix is now **7 candidates × 3 seeds × 262,144 target bytes = 5,505,024 target bytes**, executed sequentially.
- **Formal matched-budget training runs remain 0.** The 2B-byte corpus plan still has 0 approved sources and 0 assembled corpus bytes. No architecture winner or capability claim is made.
- The candidate is an ELU+1 causal linear-attention reference, not an exact RetNet, GLA, or DeltaNet reproduction.


### 15.1 Final integrated CI and candidate-level accounting

The follow-up integrated workflow **50055530046** completed successfully on 2026-12-17:
- All registry/factor-grid/family-contract/deterministic-generation audits passed.
- All four selected family-native candidate compiler/runtime steps passed: Transformer, SSM, RWKV, and linear attention.
- Seven-candidate one-step training smoke and initial loss/logit calibration passed.
- Full targeted pytest command passed: **60 tests**.
- The audit artifact reports **4 candidate variants compiled, instantiated, and runtime-validated; 996 remain schema-generated only; formal matched-budget training runs = 0**. The four validated rows comprise three `runtime_smoke_passed` and one `extended_runtime_validation_passed` (RWKV). This is deliberately not counted as 40 validated variants merely because the linear-attention family has 40 catalogue specifications.
- Artifact: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50055530046/artifacts/17117436766


### 15.2 Corpus staging preflight

A staged-data audit now exists at `scripts/audit_corpus_staging.py`, with three tests in `tests/test_corpus_staging_audit.py`. It checks the 14 active source JSONL files for required source metadata, IDs/URLs/language fields, record-level license allowlists, required domain labels, source identity, and byte-quota coverage before assembly. It reports missing shards separately from records needing repair. The HF exporter preserves nested source metadata and FineWeb-Edu scores so these checks are executable rather than documentary.

The gate reports assembly readiness only when every active source meets its quota, every checked record satisfies source-specific metadata/license/domain constraints, the source plan is valid, and all 14 approvals are recorded. It does not acquire or assemble data. Current corpus state remains 0 approved sources, 0 real staged shards, 0 assembled bytes, and 0 formal matched-budget training runs.

Verification at commit `b7c075349904a4eb891bd9ec0d3d58cb91399867`:
- Architecture Push `50057502054`: success.
- Architecture PR `50057511412`: success.
- Foundation validation `50057511481`: success, including tests and Ruff lint.
- Matched pilot budget remains 7 candidates × 3 seeds × 262,144 bytes = 5,505,024 target bytes.

## Latest verification snapshot — 2026-12-18

### 10M catalogue and candidate-level evidence

Architecture validation Run **50268070039** completed successfully on commit `3dcc54643c9187c13e3fe8857fc3e8411ba66e35`. All workflow steps passed, including the 1,000-row registry audit, 25×40 factor-grid audit, family mechanism contracts, family-specific applicability audit, selected family compilers, 100M parameter-budget audit, CPU smoke tests, matched-training dry-run, 100M trainer dry-run, seven-candidate one-step training smoke, loss calibration, source-registry/exact-byte-mixture validation, and targeted pytest.

The attached artifact is **17213682623** (`agi-10m-stage1-and-factor-grid-audits`). Its evidence boundaries are:

- 1,000 unique static candidate specifications across 25 families, 40 per family.
- 4 selected family candidate variants compiled, instantiated, and runtime-validated: 3 ordinary runtime smokes and 1 extended RWKV runtime validation.
- 996 of 1,000 registry variants remain schema-generated only.
- A one-step smoke was run for seven selected 10M candidates; this is not matched-budget convergence evidence.
- 10M formal matched-budget training runs: 0.

The factor applicability audit found 2,320 of 9,000 generic factor slots ignored (25.7778%); 960 candidate rows include at least one ignored slot; 4,880 family-native axis slots are absent from the legacy generic-vector catalogue. The independent factor-grid audit confirms 1,000 unique vectors and zero cross-family matched factor vectors. The current 1,000 rows therefore cannot be treated as a fair cross-family factorial ranking.

### 100M family parameter and CPU smoke snapshot

The selected family parameter-budget audit passed:

| Family | Actual trainable parameters | Error from 100M target |
|---|---:|---:|
| Transformer | 100,024,704 | +0.024704% |
| Diagonal SSM | 99,999,240 | −0.000760% |
| RWKV-inspired | 99,999,672 | −0.000328% |
| Linear Attention | 99,971,370 | −0.028630% |

All four selected family candidates passed 8-token CPU forward/backward with finite gradients. The 100M short-profile runs did not include an optimizer step. Linear Attention separately passed one real AdamW update at sequence length 2; this is still an optimizer smoke, not a formal training run.

The 64-token Linear Attention checkpoint-chunk profile passed on CPU (batch 1, one thread, PyTorch 2.16.0+cpu): forward 2.616 seconds, backward 4.772 seconds, peak RSS 2,126,508,032 bytes. This is one 64-token chunk, not a 2,048-token profile.

### Corpus plan evidence

The PR #47 byte-level corpus-plan audit in the same artifact reports:

- Target: 2,000,000,000 UTF-8 bytes, equivalent to byte-tokenizer token count.
- 18 sources registered, 14 active in the mixture.
- Approved sources: 0/14; strict approval gate false.
- Assembled corpus bytes: 0.
- Target allocation: Chinese 35%, English 20%, code 15%, math/logic 10%, science/technology 10%, general web 5%, books/encyclopedia 3%, other 2%.

This is a valid target plan pending human approvals, not a collected or released 2B-byte corpus.

### Evidence links

- [Successful 10M Architecture validation Run 50268070039](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50268070039)
- [Stage-1, factor-grid, family readiness, runtime and corpus-plan artifact 17213682623](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50268070039/artifacts/17213682623)

The run commit predates the later SSM/profile concurrency-only commits. Its model and candidate validation evidence is retained as a passing baseline; current 2,048-token SSM/RWKV/Transformer/Linear-Attention profile recovery remains a separate workflow.


## 16. Latest successful validation snapshot — 2026-12-18

Architecture validation Run **50346209453** completed successfully on commit `ad94ea6638462a1eba27cc0aaf40b14b1bd5c7fa`. All workflow steps passed, including candidate registry and factor-grid audits, 25 family-native mechanism contracts, applicability checks, four selected compiler smokes, 100M parameter-budget/runtime checks, seven 10M one-step training smokes, corpus-plan validation, targeted tests, and report upload.

The attached artifact is **17247379142** (`agi-10m-stage1-and-factor-grid-audits`). Read each report according to its own scope:

- **Catalogue scope:** 1,000 candidate specifications, 25 families, 40 entries per family; 1,000 unique IDs and 1,000 unique runtime signatures.
- **Candidate implementation scope:** 4 selected family-native candidate variants compiled, instantiated, and runtime-validated (Transformer, SSM, RWKV-inspired, and Linear Attention). The stage-1 coverage report still labels all 1,000 catalogue variants as pending individual implementation; the four selected compilers do not imply that the 1,000 rows have been implemented.
- **Reference prototype scope:** 3 exact-10M reference prototypes remain (Transformer, recurrent, episodic-memory); they are separate from the four selected family-specific compiler variants.
- **Matched-design scope:** still **not matched**. All 1,000 factor vectors are unique across the catalogue and zero factor vectors are shared across families.
- **Family-factor migration scope:** 2,320/9,000 generic slots are ignored (25.7778%); 960/1,000 candidates have at least one ignored generic slot; 4,880 family-native axis slots remain absent.
- **Training scope:** the seven-candidate CI one-step smoke passed, but 10M formal matched-budget training runs remain **0**. A one-step synthetic smoke is not a learning-curve result.

The factor-grid and family-native reports are not contradictory to the green workflow: they are successful audits that explicitly report remaining design and coverage gaps. The PR must not describe the catalogue as 1,000 implemented architectures or claim cross-family matched comparisons.

The same validation artifact confirms the 100M CPU smoke/profile status and corpus-plan gate. The corpus allocation remains 2,000,000,000 UTF-8 bytes / byte-tokenizer tokens with the 35/20/15/10/10/5/3/2 category mix. Fourteen sources are active in the mixture, **0/14 are approved**, strict approval is false, and assembled corpus bytes remain 0.

Evidence:
- [Successful Architecture validation Run 50346209453](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50346209453)
- [Stage-1, factor-grid, family-readiness, and corpus-plan artifact 17247379142](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50346209453/artifacts/17247379142)
