# Latest research and corpus audit — 2026-12-11

## 1. Executive summary

The new curation workflow completed and emitted a provisional 1.562B-token candidate plus a compact audit pack. The audit pack explicitly marks the dataset `release_ready: false`; all five registered source licenses remain pending, the 707-row human audit is still an unlabelled worksheet, the privacy scan is regex-limited, and the new candidate has not yet received a contamination scan.

Candidate C's first exact-parameter-count implementation and matched-control pilot have been committed. Its workflow is running; no Candidate C training result is available yet.

The latest fixed-map four-fact experiment now fits some seeds, but it still tests fact-order changes on one fixed mapping. It does not establish generalization to unseen key/value maps.

## 2. New corpus run 48737120045

Workflow: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48737120045

Artifacts:
- `agi-100m-curated-candidate-v1`, artifact ID `16510221721`, 2,062,841,388 bytes.
- `agi-100m-audit-pack-v1`, artifact ID `16509376802`, 3,371,487 bytes.

The training artifact download endpoint failed during this audit session, so its archive contents and SHA-256 could not be independently rechecked here. The audit pack does contain the run's curation report, manifest, token counts, source metadata, privacy summary, quarantine, and audit worksheet.

### Corpus counts

- Input records: 1,886,760; 1,852,604 remained after the privacy quarantine.
- Privacy-quarantined: 34,156.
- Exact duplicates: 174,612.
- Near duplicates: 96,582.
- Length filtered: 42,374.
- Encoding filtered: 776.
- Final documents: 1,538,260.
- Train tokens: 1,530,582,625.
- Validation tokens: 15,457,773.
- Test tokens: 15,920,601.
- Total: 1,561,960,999 SentencePiece tokens.
- Tokenizer SHA-256: `f3634fe460d204d679d5d5365df94c7e99137d5a6b90a05b0bf30ba20dc9668f`.

The token totals are a candidate corpus count, not a training-ready approval. They are short of the 2B target by about 438M tokens if counting all splits, or about 469M if the target is training tokens only.

### Source concentration

- `allenai/dolma3.5_pool`: 1,039,457,219 tokens.
- `wikimedia/wikipedia`: 440,518,559 tokens.
- Those two sources account for about 94.75% of the token total.
- Orca Math: 29,607,356.
- ML-ArXiv: 34,786,161.
- Armanc scientific papers: 17,591,704.

All five sources have `license_review_status=pending`; none is declared verified by this run. The Armanc source declares unknown license. Dataset-level license metadata does not settle rights in underlying works. The source mix also remains highly concentrated.

### Human audit and privacy

- Audit worksheet: 707 stratified records, seed 17, maximum 50 per language×domain stratum.
- The worksheet instructions ask a human reviewer to fill audited language/domain labels. The report contains sampling metadata, not completed label agreement or accuracy.
- Privacy scanner only checks email, private IP, and credential-like strings. Names, postal addresses, and phone numbers are not comprehensively detected.
- Quarantined rows are review candidates, not confirmed PII.
- The curation report explicitly lists license review, human labels, contamination screening, privacy review, and category validation as blockers.

**Decision: retain as a provisional research candidate only. Do not start formal pretraining from this artifact.**

## 3. Latest fixed-map four-fact run 48755320201

Workflow: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48755320201  
Artifact: `16510942520`

15 cells; five seeds per variant; 1,200 steps; 129,600 parameters per model.

| Variant | Train exact | Held-out order exact | Fit-gate cells |
|---|---:|---:|---:|
| Recurrent A | 70.00% | 68.75% | 3/5 |
| Memory B | 60.00% | 53.75% | 2/5 |
| Memory B no-read | 45.00% | 45.00% | 2/5 |

Overall: 7/15 cells passed the train-fit gate; 5/15 passed the held-out order gate.

This is an improvement over earlier runs where no cells fit, but it remains a single fixed four-fact mapping. Train/test differ only in fact order, and all cells share the same key/value assignment. Recurrent A is ahead of B on this protocol. Do not call this unseen-map meta-generalization.

## 4. Latest Candidate B copy-control ablation 48756917824

Workflow: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48756917824  
Artifact: `16506822599`

105 cells: seven read/capacity variants × five initialization seeds × three prompt permutations. Every cell fit the training examples exactly.

| Variant | OOD exact |
|---|---:|
| Learned reader, capacity 256 | 88.33% |
| Shuffled values, capacity 256 | 89.17% |
| No-read, capacity 256 | 59.17% |
| Learned reader, capacity 1 | 90.83% |
| Learned reader, capacity 2 | 88.33% |
| Learned reader, capacity 3 | 88.33% |
| Learned reader, capacity 8 | 88.33% |

The task is still the copy/invariance control: the target symbol is present directly in the prompt. The no-read drop suggests the recurrent/memory pathway helps this narrow control, but shuffled values matching or slightly exceeding the learned reader and capacity 1 outperforming larger capacities show that the score does not prove multi-slot key/value binding.

## 5. Latest long-context associative retrieval run 48756917783

Workflow: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48756917783  
Artifact: `16513538038`

30 cells across five variants and six matched seed/permutation cells each. No cell passed the training-fit gate.

| Variant | Train exact | OOD 16 facts | OOD 24 facts |
|---|---:|---:|---:|
| Recurrent A | 6.94% | 3.13% | 3.13% |
| B, capacity 64 | 11.81% | 0.52% | 0.35% |
| B, capacity 256 | 9.03% | 3.13% | 3.82% |
| B, no-read | 11.81% | 2.60% | 3.47% |
| B, shuffled values | 9.03% | 3.13% | 3.82% |

All OOD figures are diagnostic only because 0/30 cells fit training. The 64-to-256 capacity increase did not produce consistent improvement.

## 6. Candidate C implementation and active validation

Candidate C source now exists:
- `src/agi_ai/explicit_kv_memory.py`
- `scripts/run_explicit_kv_candidate_c.py`
- `tests/test_explicit_kv_memory.py`
- `.github/workflows/explicit-kv-candidate-c.yml`

Its parameter allocation is exactly 129,600 trainable scalars:
- byte embedding: 256×216 = 55,296;
- recurrent transition: 216×216 = 46,656;
- independent key/query/value/value-decoder projections: 4×(32×216) = 27,648.

Runtime memory stores separate 32-dimensional key and value vectors per slot. Query vectors address keys; weighted values are decoded through the tied byte embedding. The pilot includes learned read, disabled read, shuffled values, random read, and position-only read controls.

The workflow is currently running under IDs:
- `48768006586`
- `48768086000`
- `48768091792`

These duplicate runs were triggered by successive commits while the implementation was being corrected. The latest run is the one to use for final validation; earlier runs may reflect intermediate commits.

## 7. Next gates

1. Finish Candidate C workflow; inspect unit tests, Ruff, all per-seed reports, map-level scores, and checkpoint loads.
2. If learned read cannot fit the training maps, stop scaling and diagnose before reading OOD results.
3. Compare learned read against shuffled values, no-read, random read, and position-only read on identical seeds.
4. Trigger contamination screening against run `48737120045`, not the older corpus run.
5. Complete human language/domain labels and source-specific license/rights review.
6. Only after all corpus gates are cleared, benchmark tokenizer and run the 10M-token measured LM pilot.

No formal base-model checkpoint exists; no formal pretraining has started.


## 8. Candidate C and new-corpus screening refresh

### Candidate C v1

- Workflow [48768091792](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48768091792), artifact `16514405093`.
- 15 cells; exact 129,600-parameter count.
- Learned content read: 99.31% train exact, 65.28% OOD exact, 66.67% OOD map-macro; 2/3 seeds passed 100% train fit.
- Same architecture trained with shuffled values: 27.78% OOD exact.
- Random read: 4.17%; position-only: 26.39%; disabled read: 0%.
- This is an initial binding-sensitive signal, not a final architecture win.

### Candidate C v2

Workflow [48769644815](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48769644815) is running the expanded five-seed 1,200-step validation. The same learned checkpoint is evaluated under learned, shuffled-value, disabled, random, position-only and no-write modes. Training uses 2/4/8 facts; OOD includes 2/4/8/16 facts. The training-fit gate and inference-time binding corruption are the key decisions.

### New candidate contamination screen

Workflow [48768366292](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48768366292) successfully downloaded the artifact from curation run `48737120045`, located the frozen train split, generated the project benchmark set, and completed the exact normalized-match scan. The near-duplicate per-document shingle scan is still running. No final contamination report artifact is available until both scans and provenance upload finish.

The official dataset-card review was refreshed in [AGI-100M-DATASET-SOURCE-REVIEW.md](AGI-100M-DATASET-SOURCE-REVIEW.md). All five sources remain pending; in particular, Dolma configs need separate upstream mapping, Wikimedia requires dump-specific attribution/licensing, Orca Math's GPT-4 Turbo generation lineage must be preserved, ML-ArXiv does not carry per-paper license metadata in its current schema, and the Armanc derivative remains unknown-license.

## 9. Current branch state

- Branch: `research/agi-100m-from-scratch-v1`
- PR #30 remains open and draft; not merged.
- No formal 97.6M language-model checkpoint exists and no formal pretraining has started.


### Candidate C v2 final result

The five-seed expanded run [48769644815](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48769644815) completed successfully and produced artifact `16517030033`. All five seeds passed the 100% training-fit gate. The same trained checkpoint was evaluated with inference-time binding corruption:

- Learned read: 94.50% OOD exact, 94.84% map-macro exact.
- Shuffled values: 0.17% OOD exact.
- Random slot read: 13.33%.
- Position-only: 12.50%.
- Disabled read and no-write: 3.67% each.

OOD includes 16-fact maps although training stops at 8 facts. Accuracy by OOD fact count is 95.00% (2), 96.25% (4), 93.75% (8), and 94.38% (16). All five checkpoints passed weights-only loading. This makes Candidate C the leading associative-memory candidate for the next validation stage, while leaving language-model and AGI claims unsupported. The result still needs more seeds, new map-generation seeds, alphabet rotation, 32/64-fact tests, and a matched A/B implementation on the same protocol.


## 10. Final contamination-screen result for the latest curated corpus

The previously pending scan [48768366292](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48768366292) completed both exact and near-overlap jobs and uploaded artifact `16516067139`.

The artifact was downloaded and independently inspected:
- ZIP SHA-256: `56ff6f421635dd9a0bbf6129d18a0cd839c991c08c89475dcc27b9eeaa39bd97`.
- Corpus run: `48737120045`; split: train.
- Training corpus SHA-256: `89d0a5fbe34434c9db859fb9ba777689952fcf203c6e079186dc736f5b7303fb`.
- Corpus documents scanned: 1,507,332.
- Deterministic project benchmark documents: 2,711.
- Normalized exact matches: 0.
- Near-overlap findings at 0.8 query-shingle containment threshold: 0.

The near scan uses 8-token/character shingles and one-document containment. It is a useful project-benchmark screen, not semantic/paraphrase detection and not a scan against all external public benchmark suites. The zero-flag result must not be interpreted as proof of zero contamination.

## 11. Updated execution decisions

1. Candidate C v2 is the leading synthetic associative-memory candidate: five of five seeds reached exact training fit, and the same learned checkpoints scored 94.50% OOD exact versus 0.17% under inference-time value shuffling. Preserve the full per-seed artifact and protocol.
2. The next Candidate C stage should use at least 10 seeds, fresh map-generation seeds, key/value alphabet rotation, distractor insertion, and repeated-key overwrite/continual-write tests. Compare A/B baselines on the identical map protocol before calling C the final architecture winner.
3. The current benchmark generator uses one-byte unique keys and values. Its current alphabets do not support 32/64 unique facts. A 32/64-fact stage must first introduce deterministic multi-byte symbol IDs and update parsing/encoding/oracle tests; do not silently reuse or truncate symbols.
4. Add a numerical teacher-forced versus incremental-decoding parity test for the autoregressive A/B task trainer. Candidate C is currently a one-query explicit-slot classifier-style retrieval pilot, so its result does not substitute for that separate decoder correctness test.
5. The new corpus remains provisional: 1,538,260 documents and 1,561,960,999 total SentencePiece tokens; five registered sources, zero declared verified license reviews; the 707-row human audit worksheet has no completed human labels; privacy screening is regex-limited. The project-benchmark contamination screen found zero exact/near flags but does not clear these other release gates.
6. PR #30 remains open and draft. No formal 97.6M language-model checkpoint or full pretraining run is established by these experiments.


## 12. Candidate C v3 expanded-alphabet validation

Workflow [48776847359](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48776847359) succeeded on commit `b86771fd114a28955f3b010a2b2d3a6eed6c9451`, with artifact `16519167791`. The archive SHA-256 was independently verified as `5c1bb50c444fe521e7b91a92656f9edd9a51adc5d084966d653065cd89a107ed`. Ten seeds all reached 100% training exact match, and all ten 129,600-parameter checkpoints loaded with weights-only loading.

Using 65 printable ASCII key symbols and 65 value symbols, the learned reader scored 57.30% pooled OOD exact and 65.75% map-macro exact. Per fact count: 2=65.00%, 4=88.75%, 8=62.50%, 16=64.53%, 32=47.97%. Same-checkpoint controls: shuffled values 0.40%, random slot 7.66%, position-only 6.41%, disabled/no-write 1.69%. The 32-fact score is above the 3.125% within-map chance baseline but below the v3 32-symbol-alphabet pilot's 80.23%. This reveals a substantial symbol-space generalization gap; Candidate C does not meet the original 90% expanded-alphabet OOD gate.

Full analysis: [AGI-EXPLICIT-KV-CANDIDATE-C-V3-VALIDATION-PLAN-2026-12-11.md](AGI-EXPLICIT-KV-CANDIDATE-C-V3-VALIDATION-PLAN-2026-12-11.md).

## 13. Teacher-forced / incremental decoder parity

Workflow [48777644287](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48777644287) completed successfully. Its two tests and Ruff checks passed for both Candidate A and Candidate B. The test compares every next-byte logit across full teacher-forced execution and incremental execution, then compares final hidden state and (for B) the full memory tensor. The target includes a UTF-8 multi-byte character and the newline stop byte. The test also confirms `example_loss` equals cross-entropy over the aligned teacher-forced target logits.

This closes the previously identified decoder indexing/parity verification gap at unit-test level; it does not imply the models have learned the retrieval task.

## 14. Candidate C v4 latest-write-wins overwrite pilot

A separate overwrite-aware memory implementation and dataset protocol have been added:
- `src/agi_ai/explicit_kv_memory_overwrite.py`: exact projected-key match updates the existing slot's value instead of appending a duplicate slot. The trainable parameter budget remains 129,600.
- `src/agi_ai/explicit_kv_overwrite_retrieval.py`: each map writes two successive updates to the same key; the final update is the oracle answer. Training/OOD maps are hash-disjoint.
- Batch writes reject mixed append/overwrite patterns explicitly; the v4 runner groups examples by write-event count and uses the same two-update schedule across rows.

Contract workflows [48779339991](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48779339991) and [48779339951](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48779339951) passed their tests and Ruff checks.

### First ten-seed overwrite training result

Workflow [48779679555](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48779679555) succeeded and uploaded artifact `16521595545`. The archive SHA-256 was independently verified as `b2f80bfce60f1c185cd193bdd68ff2f4a048a5cef4678125b3ba9a4876bbbc53`.

- Dataset seed 20261213; ten initialization seeds; 1,200 steps; learning rate 0.001.
- 65 printable ASCII symbols per key/value role.
- Train unique facts 2/4/8; OOD unique facts 2/4/8/16/32.
- Two repeated updates to the same key per map; the final value is the target.
- 10/10 seeds passed 100% training exact match.
- All ten checkpoints loaded with `torch.load(weights_only=True)`; each has 129,600 trainable parameters.

| Same-checkpoint inference mode | OOD exact | Map-macro exact |
|---|---:|---:|
| Learned read | 57.34% | 66.88% |
| Shuffled values | 0.44% | 0.23% |
| Random slot | 6.09% | 12.98% |
| Position-only | 6.82% | 15.41% |
| Disabled / no-write | 1.29% | 0.94% |

Learned exact by unique fact count: 2=73.75%, 4=79.38%, 8=73.44%, 16=59.22%, 32=48.59%. This is close to Candidate C v3's 57.30% pooled OOD exact on the same 65-symbol space; overwrite support did not materially lift aggregate generalization. It does show that the latest-write-wins model can fit the two-update training protocol and remains strongly binding-sensitive under inference-time value shuffling.

The first v4 artifact does not split OOD accuracy by whether the query targets the overwritten key. Follow-up workflow [48780514878](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48780514878) adds that query-type breakdown and is still running. Until that result is inspected, do not claim that overwritten-key queries generalize as well as untouched-key queries.


## 2026-12-13 latest verified refresh

### A. Acquisition-audit schema was checked against the real workflow output

The assemble job in workflow run [48792598391](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48792598391) was inspected directly. Its actual `expansion-audit.json` schema is:

- top-level `target_training_tokens=2,000,000,000`, `actual_tokens=1,211,916,495`;
- each category contains explicit integer `target_tokens` and `actual_tokens`;
- `unique_exact_documents=848,835`, `exact_duplicate_documents_removed=10,463`;
- `overall_target_coverage=0.605958`, `all_eight_categories_nonempty=true`.

The planner's legacy explicit-quota path already accepts this exact schema; it does not need to infer target weights from another report format. Added `test_planner_accepts_real_expansion_audit_shape` with the actual category totals and assertions for the 2B budget, aggregate count, coverage and category gap. This is a fixture copied from the workflow-produced schema, not a newly downloaded/retokenized corpus.

### B. Document selection is now disk-backed on the CLI path

- Commit `ae5f367` adds `select_documents_to_files()`: JSONL candidates are inserted into a temporary SQLite database in batches of 500; a deterministic index sorts by category, SHA-256 priority, record ID and source line ordinal; selected rows stream directly to JSONL.
- The CLI uses this disk-backed function. The old list-returning `select_documents()` stays as a compatibility wrapper for small tests/callers and must not be used for the full corpus.
- The v2 selection report records the selected-manifest SHA-256 and declares the SQLite external-sort engine.
- The regression test now writes 1,050 synthetic documents, forcing multiple insert batches and checking streaming output against the compatibility path.
- Output and report are staged in same-directory temporary files and individually atomically replaced. SQLite shifts candidate storage from Python heap to temporary disk; a full-scale run still needs a disk-capacity and wall-clock benchmark.

### C. Foundation CI regression correction

The failed Foundation run [48965301880](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48965301880) had 215 passing tests and one failure. The remaining failure was a stale expected hash in `tests/test_corpus_io.py`: implementation hashes normalized `text.strip()`, but the assertion hashed leading/trailing whitespace. Commit `1d337db` updates the expected digest to normalized text. This fixes the mismatch in the test source; the corrected full Foundation CI has not yet returned a passing result in this refresh. Intermediate attempts were cancelled by subsequent PR updates, so do not mark the latest head as CI-green until a completed run is inspected.

### D. December 13 experiment replications

**Candidate B memory ablations** — [Run 48965301858](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48965301858), artifact `16613114411` (SHA-256 `e14338335104ffae61f8c6d4b858217234731257ddc68ee695c52ec3090a2bf8`).

- 105 cells: 7 variants × 5 initialization seeds × 3 prompt permutations; 500 steps; 129,600 trainable parameters.
- All variants passed the easy training-copy task (120/120 train queries per variant).
- Learned-cap256 scored 106/120 OOD; shuffled-values-cap256 107/120; no-read-cap256 71/120; learned-cap1 109/120.
- Read-enabled variants beat no-read on this narrow copy task, but shuffled values tie/edge the learned reader. Correct key/value binding is not required for the observed score. The task is not an independent fact-table associative lookup. Capacity 1's +3 answers are not enough to select an architecture.

**Associative retrieval shared-map v4** — [Run 48965301920](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48965301920), artifact `16615295741` (SHA-256 `eef96f11daf1b49189655041831ee4eb48a75613257c8dff61dd49aaae00236e`).

- 30 cells: 5 variants × 3 model seeds × 2 map permutations; 1,200 steps; 129,600 trainable parameters.
- 0/30 cells reached 100% training exact match. The train-fit gate failed across all variants.
- OOD exact scores were 1.04%–3.91%, near the 3.125% uniform-guess baseline for 32 possible values.
- No architecture ranking is valid. Stop OOD comparison until a training-fit curve passes the G1 gate.

### E. Corpus and training status unchanged

The 848,835-document / 1,211,916,495-token inventory is an acquisition snapshot, not a frozen train release. The eight source categories still require independent human category/quality review, source-level rights verification, privacy review and full benchmark-contamination gates. No full train document index or real document-selection manifest has been generated by this update. No 2B training corpus has been approved, and no formal 97.6M-parameter pretraining run or trained checkpoint is claimed.

PR #30 remains open and draft; it has not been merged.


## 2026-12-13 engineering update: raw-int32 stream and mmap trainer

- Commit `c18c5314568005d6fb32f532b0e8109ba4b0f3e6` introduced `src/agi_ai/token_storage.py`, a raw little-endian int32 writer/reader.
- `scripts/encode_corpus.py` retains the legacy `torch` output by default and now supports `--storage-format raw-int32`. In raw mode it encodes one document at a time, writes token IDs plus EOS directly to disk, and records `token_start` / `token_end_exclusive` in the JSONL index. The manifest records token count, byte length, token-ID min/max and file/index/input/tokenizer SHA-256 values.
- `scripts/pretrain_lm100m.py` supports `--tokens-format raw-int32` and `--token-manifest`, maps the token file with `torch.from_file`, and can perform a full digest pass via `--verify-token-sha256`. Validation tokens support the same storage format.
- On the first Foundation CI run for `c18c531`, raw encoding completed and the raw mapped tensor exactly matched the legacy `.pt` tensor. The remaining smoke failure came from feeding 16K-tokenizer IDs to a 256-vocabulary tiny model. The CI fixture has been corrected to produce a separate 0–255 raw-int32 token stream and matching manifest for the tiny-model training smoke.
- The corrected workflow is running on current PR head `36a811107fc764aa9b9df12a290949a3c429ea24`; Foundation validation run `49057883889` was queued at the last check. No pass is claimed yet.
- Local Git clone verification was blocked because this execution environment could not resolve `github.com`; GitHub Actions remains the authoritative full test result.

### Scale boundary

The raw-int32 path removes corpus-sized Python `list[int]` construction from encoding and uses a file-backed CPU tensor for training. It has only been exercised on the small CI fixture; there is no measured 1.2B-token encoding runtime, disk throughput, RSS, page-cache profile or multi-epoch training benchmark. The current random-window sampler maps the corpus but may page-fault heavily under random access; a block-local/shuffled-window sampler and I/O benchmark are the next performance work. The 848,835-document acquisition artifact has not yet been converted into a reviewed train split or real token file.


## 2026-12-13 并行推进结果总更

### 1. Foundation CI 当前失败范围已收敛

- 最新已完成 Foundation run: [49058008497](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49058008497)，失败发生在最后的 `ruff check .` 阶段。
- pytest 阶段已完成，后续 smoke 步骤全部执行：旧 torch tensor 训练与 resume、SentencePiece 编码、raw-int32 编码、raw 文件与旧 `.pt` token 逐项相等、raw mmap train、raw mmap validation loss。
- 唯一阻塞是 6 条 Ruff 规则：audit sampler 的 PIE810、planner 的 TRY004×2 / SIM102 / UP012、corpus hash fixture 的 UP012。该提交将逐项修正并增加实际类型错误断言；修复后 CI 结果待下一 head 运行确认。

### 2. 600 条人工抽审包已产生

- Human-audit workflow [49058005068](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49058005068) 成功；Artifact ID `16651764467`，SHA-256 `263a81486537ac4af9c3796aa849b43461f79700c8bc7eef30caf10128d5858a`。
- 848,835 篇去重库存、10,463 个精确重复删除、0 个跨类别重复，与 acquisition audit 完全一致。
- 600 条样本 / 12 个 strata / 每层 50 条。人工标签仍为空白；五个来源许可证状态仍均为 pending。可进入标注环节，但不能由抽样成功推导为人工审核完成。

### 3. Candidate C v5.1 预算敏感性完整结果

- 70-cell matrix [48830116914](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48830116914)：70/70 success。
- Zero-step baseline [48831040231](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48831040231)：10/10 success。
- 在 100 updates，0/10 通过 train fit；OOD learned exact 均值 6.23%。
- 在 200、400、600、800、1,200、2,400 updates，每档均 10/10 train fit、10/10 OOD learned exact=100%。zero-step OOD learned exact 平均仅 0.3125%。
- 在抽查的 200-update matched cell 中，learned 480/480，latest-slot/first-slot 各 32/480，permuted-values 38/480，query-modulo-slot 34/480，disabled/no-write 各 11/480；各 fact-count 和 updated/untouched query subgroup 均为 100%。
- 200 是当前 discovery matrix 观察到的最小成功预算，不是最终确认后的默认值。要用未见模型/数据种子对照 1,200-update baseline 后再定版。
- 实验仅支持 v5.1 合成 byte-symbol 记忆协议，不支持自然语言能力或 AGI 声称。

### 4. 语料实际库存和训练状态

848,835 篇、1,211,916,495 Token 仍是 acquisition snapshot。全量 train split 尚未完成人工类别/质量审查、许可证核验与数据冻结；本轮生成的是 600 条抽审包，不是全量 train document index 或最终选择清单。raw-int32 编码和 mmap 训练入口已经实现并进入 CI，但尚未在 1.2B Token 文件上实测 RSS、I/O 吞吐或多轮训练性能。正式预训练与正式 checkpoint 均未建立。


## 2026-12-13 v5.1 confirmation and v5.2 next-stage design

- The v5.1 unseen-seed confirmation workflow was added at .github/workflows/explicit-kv-v5-1-confirmation.yml and triggered as run [49058720572](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49058720572).
- It contains 30 paired jobs: 5 previously unused model seeds (131/157/181/211/239) × 3 previously unused data seeds (20261216/20261217/20261218) × 200/1,200 optimizer updates. At the last check, 1 job was in progress and 29 were queued; no confirmation result is claimed.
- The aggregate gate is fixed in advance: 200 must fit train, remain within 2 percentage points of 1,200 on paired OOD exact match, keep every fact-count and query-type subgroup at least 98%, beat latest-slot, and preserve disjoint schedule/map/history hashes.
- Architecture audit clarified that v5.1's read path is learned query/key similarity attention, while overwrite-slot identification currently uses exact equality of encoded key vectors in the writer. The v5.2 plan therefore moves beyond one-byte symbols to two-byte composite keys, unseen full key combinations, 64-fact maps, distractor writes and controlled key perturbation.
- Detailed v5.2 protocol: AGI-EXPLICIT-KV-CANDIDATE-C-V5-2-COMPOSITIONAL-KEY-VALIDATION-PLAN-2026-12-13.md. This is a design document; no v5.2 implementation or run exists yet.

## 2026-12-13 2B 语料缺口按类别重新核算

当前 1,211,916,495 Token 的库存全局净缺口为 788,083,505 Token；但目标权重按类别封顶后，可直接计入的库存只有 872,320,179 Token。数学逻辑和教育教程当前合计超配 339,596,316 Token，因此六个不足类别真正需要定向补采的量为 1,127,679,821 Token：
- 中文通用 560,186,865
- 英文通用 251,455,663
- 科学技术 150,856,270
- 代码 85,322,905
- 书籍百科 69,767,563
- 其他语言 10,090,555

数学逻辑超配 334,713,359，教育教程超配 4,882,957。该差额说明只按全局 Token 总量规划会低估类别采集工作量。当前数值来自预测 primary_category，600 条人工抽审标签仍为空，所有来源许可证审核仍 pending；人工纠错和质量筛除后必须重跑配额。
