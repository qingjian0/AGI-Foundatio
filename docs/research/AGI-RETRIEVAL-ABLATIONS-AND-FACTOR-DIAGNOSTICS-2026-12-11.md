# Retrieval ablations and factor diagnostics — 2026-12-11

## Executive result

The latest controlled experiments do not establish key/value associative retrieval. Candidate B's memory-read path improves a short compositional copy task relative to disabling reads, but shuffling the memory value bank does not reduce performance. The copy task target is the symbol already present in the prompt, so these results are evidence about a copy/generalization control and memory-path optimization effects, not evidence that the model binds a query key to the correct stored value.

A separate factorized retrieval diagnostic shows that models can sometimes localize the key, but almost never copy the associated value exactly on held-out examples. The joint exact-match gate remains zero on OOD.

## Candidate B memory ablations

- Workflow: [Run 48749640473](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640473)
- Artifact: `16503585107`, `candidate-b-memory-ablations-v1`
- Artifact SHA-256: `96eae6008c4cb19f15b7b7b7d6aff3e90f489622a195cb9a98a4721b10ebd439`
- 7 variants × 5 initialization seeds × 3 permutation seeds = 105 cells.
- Every cell uses 8 training examples and 8 OOD examples, 500 optimizer steps, batch size 4, learning rate 0.001, and 129,600 trainable parameters.
- Every cell passed the training exact-match gate (15/15 per variant).
- All 105 checkpoint files were independently loaded with `torch.load(..., weights_only=True)`; 105/105 succeeded.

| Variant | Memory read mode | Capacity | Train Exact Match | OOD Exact Match |
|---|---|---:|---:|---:|
| learned-cap256 | learned | 256 | 100.00% | 88.33% |
| no-read-cap256 | disabled | 256 | 100.00% | 59.17% |
| shuffled-values-cap256 | shuffled values | 256 | 100.00% | 89.17% |
| learned-cap1 | learned | 1 | 100.00% | 90.83% |
| learned-cap2 | learned | 2 | 100.00% | 88.33% |
| learned-cap3 | learned | 3 | 100.00% | 88.33% |
| learned-cap8 | learned | 8 | 100.00% | 88.33% |

The read-enabled conditions outperform the no-read control by 29.16–31.66 percentage points, but the shuffled-value condition is 0.84 points above the normal learned reader. Capacity 1 is numerically highest, and increasing capacity from 1 to 256 does not improve this task.

**Task limitation:** `build_copy_lookup_splits` creates prompts of the form `P<symbol>|` or `Q<symbol>|`, with the target equal to the same symbol in the prompt. The OOD split swaps the prefix for each symbol. It does not present a separate fact table containing key/value bindings. Therefore:
- The result supports a prefix/symbol copy-generalization effect.
- The no-read gap suggests the memory path affects performance or optimization.
- The shuffled-value result shows that correct key/value binding is not required to obtain the observed score.
- These results do not establish associative lookup, memory capacity scaling, or key-conditioned retrieval.

## Factorized retrieval diagnostic

- Workflow: [Run 48742053650](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48742053650)
- Summary artifact: `16503291338`, `retrieval-diagnostic-summary`
- Artifact SHA-256: `052527079c0d75caefd0d417020a32aa9903cce332a38675ce1c9990e55f8974`
- Two candidates, three seeds (17, 29, 43), six reports total.

| Candidate | Train key localization | Train value-copy exact | Train joint exact | OOD key localization | OOD value-copy exact | OOD joint exact |
|---|---:|---:|---:|---:|---:|---:|
| EPI-005 v1 | 54.75% | 13.35% | 8.29% | 31.83% | 0.00% | 0.00% |
| V2-024 v2 | 51.00% | 10.38% | 6.29% | 28.90% | 0.04% | 0.00% |

OOD byte accuracy was 39.23% for EPI-005 and 38.60% for V2-024. Neither candidate passes the joint exact-match gate. Key localization alone is not successful retrieval: the model must also reproduce the correct value for the located key.

## Five-seed delayed-retrieval pilot

- Workflow: [Run 48749640364](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640364)
- Artifact: `16503092509`, `cognitive-task-v0-five-seed-pilot`
- Artifact SHA-256: `c5b5ddc8341152e0c35558eb50f5c3a937b65ac061ba5cc6b9ce867284ddb762`
- Five seeds (17, 29, 43, 71, 101), 8 train and 8 OOD examples per seed, 100 optimizer steps.

| Candidate | Train Exact Match | OOD Exact Match | Train byte accuracy | OOD byte accuracy |
|---|---:|---:|---:|---:|
| A | 0.00% | 0.00% | 11.07% | 4.64% |
| B | 0.00% | 0.00% | 13.57% | 7.50% |

Both candidates fail the training fit gate across all five seeds. These results cannot be used to rank their retrieval generalization.

## Checkpoint serialization regression

- Initial workflow: [Run 48750051743](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48750051743) — the weights-only round-trip test passed, but Ruff failed on one unused import.
- Follow-up workflow: [Run 48750310001](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48750310001) — success.
- The regression test saves a checkpoint whose config contains `pathlib.Path` values, loads it with `torch.load(weights_only=True)`, and verifies that path values are stored as strings.
- This validates the checkpoint payload format for the tested path; it does not retroactively validate every previously generated checkpoint.

## Decision and next experiment

1. Do not promote Candidate A or B as an associative-retrieval architecture based on these results.
2. Keep the copy task as a control, clearly labeled as prefix/symbol copy generalization.
3. For the next retrieval task, present an explicit fact table with independently randomized keys and values; the query must identify a key and the target must be the value bound to it.
4. Include shuffled key/value bindings, no-read, and symbolic-oracle controls in the same matched-seed protocol.
5. Report key localization, value-copy exact match, joint exact match, and answer-stop accuracy separately.
6. Require the training fit gate to pass before interpreting held-out map performance.

These are small synthetic byte-level experiments. They do not establish natural-language retrieval, long-context memory, or general reasoning.


## 2026-12-13 复现实验：Candidate B memory ablations

- Workflow: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48965301858
- Artifact: 16613114411, candidate-b-memory-ablations-v1；大小 50,362,187 bytes；SHA-256 `e14338335104ffae61f8c6d4b858217234731257ddc68ee695c52ec3090a2bf8`。
- 105 cells = 7 variants × 5 initialization seeds (17/29/43/71/101) × 3 permutation seeds (101/202/303)；每个 cell 8 train + 8 OOD、500 steps、batch 4、learning rate 0.001、129,600 trainable parameters、2-byte decode cap。
- 每个 variant 汇总 15 cells，即 120 train queries 和 120 OOD queries；全部 7 variants 的 train exact match 均为 120/120，符号 Oracle 的 train/OOD exact match 均为 100%。

| Variant | OOD exact match | OOD correct/120 | Mean seconds/cell |
|---|---:|---:|---:|
| learned-cap1 | 90.83% | 109/120 | 3.696 |
| shuffled-values-cap256 | 89.17% | 107/120 | 3.921 |
| learned-cap256 | 88.33% | 106/120 | 3.843 |
| learned-cap2 | 88.33% | 106/120 | 3.884 |
| learned-cap3 | 88.33% | 106/120 | 3.836 |
| learned-cap8 | 88.33% | 106/120 | 3.812 |
| no-read-cap256 | 59.17% | 71/120 | 2.033 |

### 配对复核

- no-read 相对 learned-cap256 少 35/120 个正确 OOD 答案（-29.17 个百分点）；15 个相同 seed × permutation cell 中，14 个更差、1 个更好。
- shuffled-values 相对 learned-cap256 多 1/120 个正确答案（+0.83 个百分点）；15 个配对 cell 中 1 个更好、14 个持平。
- learned-cap1 相对 learned-cap256 多 3/120 个正确答案（+2.50 个百分点）；15 个配对 cell 中 2 个更好、13 个持平，没有 cell 变差。容量 2/3/8 与 256 的总数完全相同。

### 决策

本次结果复现了 read-enabled 与 no-read 在简单任务上的差距，但 shuffled-values 仍与正常读取几乎相同，说明正确的 key/value 对齐不是获得高分的必要条件。该任务依然是提示符号复制/泛化控制，不是独立事实表上的 key-conditioned lookup。cap1 的 +3 个答案不足以宣布最优容量；不选出 Memory B 架构赢家，不把结果外推为关联检索或 AGI 能力。
