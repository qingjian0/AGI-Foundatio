# Associative memory architecture research and next experiment — 2026-12-11

## Executive decision

Do not promote Candidate A or Candidate B. The best next research direction is an **explicitly separated key/value memory with a write protocol**, evaluated against the existing hidden-state memory and a recurrent baseline. Keep the 97.6M decoder-only language-model track independent.

The current Candidate B stores prior hidden states, projects those states into retrieval keys, and also uses the same hidden states as values. Its shuffled-value ablation remains at 89.17% on the copy-control task versus 88.33% for the learned reader, while capacity 1 is 90.83%. This is a strong indication that the copy-control score does not require correct key/value binding. On actual multi-map four-fact retrieval, B scores 6.56% OOD against a 6.25% uniform-alphabet baseline, and no-read scores 7.19%; no model passes the training-fit gate. Increasing steps alone has not solved the task.

## 1. What the external research suggests

These papers are design references, not claims that their results will transfer to this 129,600-parameter CPU project.

### 1.1 Separate storage content from retrieval address

The 2025 Neuron viewpoint *Key-value memory in the brain* emphasizes that storage values and retrieval keys serve different computational roles. A system can preserve information faithfully while learning a discriminative address space. This motivates separate key and value representations rather than using one hidden state for both roles.

Reference: https://doi.org/10.1016/j.neuron.2025.02.029

### 1.2 Do not assume a single compressed recurrent state is enough

The 2026 TMLR paper *LoLA: Low-Rank Linear Attention with Sparse Caching* combines three memory paths: a recent sliding window, a sparse global cache for hard-to-compress items, and a recurrent state for generic information. The paper reports a large pass-key retrieval improvement over its linear-attention baseline. The transferable design idea is a hybrid memory hierarchy, not its reported score.

Reference: https://openreview.net/forum?id=3KhDA252y3

### 1.3 The write operation matters as much as read capacity

The ICLR 2026 New Frontiers in Associative Memory workshop paper *GradMem* compares forward-only memory writes with gradient-based writes. Its reported controlled KV-retrieval results show that the memory update rule strongly affects capacity; meta-learned initialization and a small number of test-time updates outperform the corresponding forward-only write in its setup. This is a promising later-stage branch, but it adds inner-loop optimization and should not be the first implementation in this repository.

Reference: https://openreview.net/pdf?id=Wdzhnmu5HR

### 1.4 Benchmark structure must require actual binding

The Multi-Query Associative Recall (MQAR) benchmark embeds many independent key/value pairs, then asks multiple queries at different positions. A 2026 Nature Communications study uses MQAR to test associative recall across memory/model sizes. This is closer to the required test than prefix/symbol copy, because the answer is not already present as the target symbol adjacent to the query.

Reference: https://www.nature.com/articles/s41467-026-77929-8

## 2. Diagnosis of the current repository

### Candidate A

- 360-dimensional recurrent state.
- Rank-52 recurrent update.
- 129,600 trainable parameters.
- No explicit external memory.

### Candidate B

- 240-dimensional recurrent state.
- 22-dimensional learned query/key projections.
- FIFO of previous 240-dimensional hidden states.
- Same stored hidden vector acts as both address source and retrieved value.
- 129,600 trainable parameters.
- Memory capacity is runtime state, not learned parameter count.

The key design limitation is not merely capacity. Candidate B's current read operation is:

1. Project the current state into a query.
2. Project every stored hidden state into a key.
3. Softmax query/key scores.
4. Weighted-sum the original hidden-state bank.

There is no explicit event that says “write this key with this value,” no independently encoded value payload, and no explicit query-key binding test in the copy-control task.

The latest real associative retrieval results are decisive for model selection:
- Multi-map four-fact: B 6.56% OOD; no-read 7.19%; A 2.19%; full-alphabet chance 6.25%.
- 4,800-step target-weighted calibration: all variants fail the training-fit gate.
- Fixed-map permutation results do not establish map-level meta-generalization.

Therefore the correct decision is to keep A and B as baselines, not winners.

## 3. Proposed architecture C: Explicit KV Episodic Memory

### 3.1 Data flow

Use a structured byte-level protocol for the first controlled test:

```text
<WRITE><KEY> K17 <VALUE> V4 </WRITE>
<WRITE><KEY> K02 <VALUE> V9 </WRITE>
...
<QUERY> K17 <ANSWER>
```

At write time:
- Encode the key span into a key vector (k_i).
- Encode the value span into an independent value vector (v_i).
- Store the pair ((k_i,v_i)) in a bounded memory bank.
- Do not use the answer target or future query while writing.

At query time:
- Encode the query key into (q).
- Score stored keys using scaled cosine or dot-product similarity.
- Retrieve the corresponding value vector, not the key vector.
- Decode the value span autoregressively.

The first implementation should use explicit slots rather than a dense associative matrix. This makes key/value swaps, deletion, slot shuffling, and retrieval traces easy to audit.

### 3.2 Parameter and runtime budget

Keep the trainable parameter count at exactly 129,600 for A/B/C comparisons. Runtime memory capacity must be reported separately from trainable parameters.

C should allocate its parameter budget across:
- byte/token embedding and tied output projection;
- key encoder;
- value encoder;
- query encoder;
- recurrent/context transition;
- write/read gates.

Do not claim parameter matching until the implementation's exact trainable tensor count and tied-weight storage are tested. Report runtime memory bytes as a separate metric.

### 3.3 Required controls

Run all controls with identical seeds, maps, optimizer steps, and token counts:

| Control | Change | What it tests |
|---|---|---|
| C-full | Independent learned keys and values | Main explicit KV design |
| C-no-read | Write normally, suppress retrieval | Whether read path is useful |
| C-shuffle-values | Permute values while retaining keys | Whether correct binding matters |
| C-shuffle-keys | Permute keys while retaining values | Whether query address matters |
| C-random-read | Random slot selection | Whether content addressing matters |
| C-position-read | Select by slot position only | Whether order is a shortcut |
| C-no-write | Keep memory empty | Whether writing is required |
| C-oracle | Exact symbolic dictionary | Task/data correctness ceiling |

The symbolic oracle must reach 100% on every generated split before model training starts.

## 4. Benchmark v2: staged difficulty

Each map is a complete independent key/value dictionary. Train and OOD map hashes must be disjoint. Every map should receive queries for all keys, so map-level accuracy can be computed without treating correlated queries as independent samples.

### Stage 0 — protocol and oracle

- 2 key/value pairs.
- One-byte keys and one-byte values.
- 2 training maps.
- 100% symbolic-oracle exact match.
- Unit tests for delimiter parsing, key/value spans, map hashes, and target alignment.

### Stage 1 — single-map memorization

- 2 pairs, one fixed map, all keys queried.
- Require 100% free-running train exact match in at least 4/5 seeds.
- Report teacher-forced byte accuracy, greedy exact match, first divergent byte, stop-token accuracy, and per-key results.
- If this fails, stop scaling and diagnose optimization/decoding.

### Stage 2 — unseen maps

- 2 and 4 pairs in training; held-out maps with the same pair count.
- Randomize key/value assignments and fact order independently.
- Use a disjoint map split and no repeated key/value mapping signature.
- Require train fit before interpreting OOD.

### Stage 3 — distractor and capacity scaling

- Train on 2/4/8 pairs.
- Test on 8/16/32 pairs.
- Add irrelevant facts, duplicate-looking keys, and variable fact order.
- Report exact match by query position and distance from write to query.

### Stage 4 — multi-query and continual write

- Multiple queries per map, including repeated and alternating queries.
- Insert new facts after earlier queries.
- Test overwrite semantics and conflicting updates.
- Test whether one query changes subsequent retrievals.

### Stage 5 — natural-language bridge

Only after the synthetic KV gates pass:
- Add natural-language paraphrases of write/query instructions.
- Keep a held-out paraphrase split.
- Test multi-hop queries separately.
- Do not treat synthetic success as language understanding.

## 5. Metrics and statistical unit

Report at least:
- exact value match;
- per-byte accuracy;
- teacher-forced exact match;
- free-running exact match;
- first-divergence position;
- key-address top-1 accuracy;
- value-copy accuracy conditional on correct address;
- binding sensitivity (performance drop under shuffled values);
- map-macro exact match;
- query-position and write-query-distance curves;
- wall time, tokens/s, peak host memory, and runtime memory bytes.

The primary generalization unit is the map, not the individual query. Report per-seed and per-map distributions. Do not pool thousands of queries into a misleadingly narrow interval when they share a small number of maps.

Chance baselines must be explicit:
- uniform over the full value alphabet;
- uniform over values present in the current map;
- symbolic oracle;
- frequency-only and most-common-value baselines.

## 6. Implementation order

1. Add a standalone benchmark generator/parser and symbolic oracle; no model changes.
2. Add data-integrity tests: no train/OOD map overlap, all keys unique within a map, all values valid, every query has exactly one target, and shuffled controls preserve counts.
3. Add a minimal explicit-slot KV module and exact parameter accounting.
4. Add one-step/one-map overfit tests and compare teacher-forced versus free-running outputs.
5. Add the matched-seed C-full/C-ablation workflow.
6. Only after Stage 1 passes, expand to multi-map and context extrapolation.
7. Keep the existing Candidate A/B and old tasks as frozen controls.

Avoid starting with gradient-based writes, large associative matrices, or hybrid caches before the explicit-slot baseline is understood. These are follow-up candidates after the basic write/read protocol passes.

## 7. Independent language-model track

The 97.632M decoder-only model remains a separate deliverable. Synthetic retrieval experiments do not need to block the corpus and language-model pilot, and a retrieval win would not substitute for real next-token validation.

The ordered gates remain:
1. Finish the currently running corpus curation and inspect its actual artifacts.
2. Complete source/license review and the human quality-label audit.
3. Run the new candidate's contamination scan on the exact new corpus SHA.
4. Train and compare tokenizers on the same frozen, audited corpus.
5. Measure target GPU throughput and peak memory.
6. Run a measured 10M-token pilot and evaluate validation loss/bits-per-byte.
7. Only then decide whether to advance toward the 2B-token target.

## 8. Current execution snapshot

At the latest refresh:
- Branch head: `bba4fdeddda8aad5c6ea13409b324141acba3cef`.
- PR #30: open, draft, not merged.
- Run `48737120045`: curation still executing exact/near deduplication, scoring, and deterministic split; no artifact yet.
- Run `48755320201`: four-fact retrieval training still executing; no artifact yet.
- Run `48749640384`: context-length extrapolation still executing; no artifact yet.

Do not change the curation scripts/workflow while the active curation run is executing. When each run completes, download and inspect artifacts rather than relying on the green check alone.

## 9. Decision

**Best next model experiment: explicit, separately encoded key/value slot memory (Candidate C), with binding-destruction controls and an oracle-verified staged benchmark.**

**Best next project-level priority: finish and audit the new corpus pipeline in parallel, then run the measured 10M-token language-model pilot.**

No current evidence supports calling Candidate A or B the best associative-memory architecture, and no formal 97.6M base-model checkpoint exists yet.


## 10. Initial benchmark implementation status

The first implementation slice is now on the research branch:

- `src/agi_ai/explicit_kv_retrieval.py`: deterministic complete-map generator with one query per stored key, stable SHA-256 map signatures, disjoint train/OOD map hashes, and a shuffled-value binding control.
- `src/agi_ai/symbolic_oracle.py`: prompt-only solver for the explicit write/key/value/query protocol; it does not read target or metadata.
- `tests/test_explicit_kv_retrieval.py`: seven tests for oracle correctness, full query coverage, map-hash disjointness, target/metadata independence, binding permutation, missing-key rejection, and duplicate-key rejection.
- `.github/workflows/explicit-kv-benchmark.yml`: dedicated CPU test and Ruff workflow.
- Validation: [Run 48757062642](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48757062642) completed successfully; 7/7 tests passed and Ruff reported all checks passed.

This validates the benchmark contract and oracle only. Candidate C's learned memory module and training results have not yet been implemented or evaluated.


## 11. Candidate C first matched-seed pilot result

Workflow [48768091792](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48768091792) completed successfully and uploaded artifact `16514405093`.

The final workflow revision passed all Candidate C unit tests. The pilot ran 15 cells: five read modes × three seeds (17, 29, 43), 400 optimizer steps per cell, with 16 disjoint training maps and 8 disjoint OOD maps across 2- and 4-fact settings.

| Mode | Train exact | OOD exact | OOD map-macro exact | Train-fit cells |
|---|---:|---:|---:|---:|
| Learned content read | 99.31% | 65.28% | 66.67% | 2/3 |
| Shuffled values | 100.00% | 27.78% | 35.42% | 3/3 |
| Position-only | 56.25% | 26.39% | 28.13% | 0/3 |
| Random read | 46.53% | 4.17% | 3.13% | 0/3 |
| Disabled read | 52.08% | 0.00% | 0.00% | 0/3 |

Chance from choosing uniformly among the values present in a map is 50% for 2-fact maps and 25% for 4-fact maps. Since OOD evaluation contains equal numbers of maps, the map-level chance average is 37.5%. The example-weighted chance is 33.33% because 4-fact maps contribute twice as many queries. Learned read exceeds both baselines in this pilot.

### Capacity-specific observation

- Learned-read 2-fact OOD map-macro accuracy: 70.83%.
- Learned-read 4-fact OOD map-macro accuracy: 62.50%.
- Shuffled-value 2-fact OOD map-macro accuracy: 58.33%.
- Shuffled-value 4-fact OOD map-macro accuracy: 12.50%.

The sharp drop for shuffled values on 4-fact maps is a first binding-sensitive signal. The learned reader's OOD exact score exceeds shuffled values by 37.50 percentage points overall. It also exceeds position-only and random-read controls.

### Interpretation and limits

This is the first Candidate C result that supports the explicit key/value binding hypothesis on a genuinely disjoint-map benchmark. However:
- Only two of three learned-read seeds reached 100% training exact match; seed 29 reached 97.92%.
- Only three seeds were tested.
- The benchmark uses single-byte symbolic keys and values, not natural language.
- Only 2- and 4-fact maps were tested.
- The shuffled-value control was trained under the shuffled-value condition, not just evaluated as a post-hoc corruption of the learned checkpoint. A follow-up should evaluate each learned checkpoint both with correct and shuffled value banks to isolate inference-time binding sensitivity.
- The random-read baseline is deterministic pseudo-random slot selection based on query byte, not a stochastic Monte Carlo baseline.

**Decision:** promote Candidate C to the next validation stage, not to a final winner. Increase training-fit reliability, add inference-time binding corruption on the same checkpoint, and test 8/16-fact maps with at least five seeds before making an architecture ranking claim.


## 12. Candidate C v2 five-seed binding and capacity result

Workflow [48769644815](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48769644815) completed successfully. Artifact [16517030033](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48769644815/artifacts/16517030033) contains five JSON reports, five checkpoints, and the aggregate summary. The artifact was downloaded and inspected; all five checkpoints loaded with `torch.load(..., weights_only=True)`.

### Protocol

- Five seeds: 17, 29, 43, 71, 101.
- 1,200 optimizer steps per seed.
- Exactly 129,600 trainable parameters per model.
- Train: 2/4/8 facts, 8 disjoint maps per length = 24 maps and 112 query examples.
- OOD: 2/4/8/16 facts, 4 disjoint maps per length = 16 maps and 120 query examples.
- Every map is queried once per key.
- The same learned checkpoint is evaluated under all inference-time read controls; only the read operation is changed.

### Aggregate results

All five seeds reached 100% training exact match (5/5 fit gates).

| Inference mode on the same trained checkpoint | OOD exact | OOD map-macro exact |
|---|---:|---:|
| Learned content-addressed read | **94.50%** | **94.84%** |
| Shuffled values | 0.17% | 0.63% |
| Random slot read | 13.33% | 15.63% |
| Position-only slot read | 12.50% | 23.05% |
| Disabled read | 3.67% | 3.83% |
| No-write | 3.67% | 3.83% |

### OOD exact by fact count

| OOD facts | Learned read | Shuffled values | Within-map random choice |
|---:|---:|---:|---:|
| 2 | 95.00% | 2.50% | 50.00% |
| 4 | 96.25% | 0.00% | 25.00% |
| 8 | 93.75% | 0.00% | 12.50% |
| 16 | 94.38% | 0.00% | 6.25% |

The map-level chance average across equally weighted map counts is 23.44%; the example-weighted chance across the 120 OOD queries is 13.33%. Learned read is far above both. The shuffled-value control is effectively at zero, showing that correct key/value binding is required for this task, rather than merely storing or copying values.

### Decision

This is strong evidence that Candidate C learns the intended explicit key/value retrieval operation on the tested synthetic benchmark:
- all five seeds fit the training maps;
- unseen key/value maps are retrieved accurately;
- performance remains high at 16 facts, beyond the largest training map size of 8;
- inference-time value permutation destroys retrieval;
- random, position-only, disabled and no-write controls do not reproduce the result.

Promote Candidate C to **leading associative-memory candidate for the next validation stage**. This is not a general-language or AGI result, and it is not yet a head-to-head comparison with A/B using an identical model interface. Next gates: at least 10 seeds, new random map-generation seeds, key/value alphabet rotation, 32/64-fact capacity tests, distractor insertion, overwrite/continual-write tests, and a matched A/B baseline adapted to the same explicit-KV protocol.
