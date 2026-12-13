# Candidate C v5.1 Optimizer-Step Sensitivity — Interim Results

Date: 2026-12-12

## Scope

This is an interim execution note for the paired 70-cell step-sensitivity matrix (5 model seeds × 2 dataset seeds × 7 optimizer-update budgets). It is not the final analysis and must not be used to select the production training budget.

## Verified completed cells

The first four completed cells all use model seed 17:

| Model seed | Dataset seed | Optimizer updates | Train exact | OOD learned exact | OOD latest-slot exact |
|---:|---:|---:|---:|---:|---:|
| 17 | 20261214 | 100 | 6.5972% | 5.0000% | 2.2917% |
| 17 | 20261215 | 100 | 5.7639% | 4.1667% | 1.6667% |
| 17 | 20261214 | 200 | 100% | 100% | 6.6667% |
| 17 | 20261215 | 200 | 100% | 100% | 6.6667% |

The values above were read from the completed GitHub Actions job logs. Each of the four cells passed its workflow structural/checkpoint assertions and uploaded its own report/checkpoint artifact. The parameter budget reported by each job is exactly 129,600.

## Early interpretation

- At 100 updates, model seed 17 did not fit the training set on either dataset seed; OOD exact match was also low.
- At 200 updates, the same model initialization reached 100% train and OOD exact match on both dataset seeds.
- Latest-slot control remained at 6.67% OOD in the two 200-update cells, so the learned read path substantially outperformed this specific positional baseline in these cells.
- This sharp transition suggests a learning threshold between 100 and 200 updates for model seed 17 under these two dataset seeds.

## Limits

- Only one model initialization seed is represented.
- The 200-update result is replicated across two dataset seeds, not across independent model seeds.
- Per-fact-count and per-signature metrics have not yet been audited from the uploaded JSON artifacts.
- The zero-update initialization baseline is a separate queued 10-cell workflow.
- The remaining 66 trained cells are not yet complete.
- No training budget is selected from these interim observations.

## Current execution

- Trained matrix run: 48830116914; 70 total jobs.
- At the time of this note, 4 jobs had completed successfully; the remaining cells were running or queued.
- Zero-update baseline run: 48831040231; 10 total jobs, queued at the time of this note.

Final selection requires the full paired matrix, per-fact-count subgroup checks, between-seed variability, checkpoint audits, and comparison against the zero-update baseline.


## 2026-12-13 完整矩阵复核：200 次更新达到发现集最低门槛

### 运行与代码版本

- 70-cell workflow: [48830116914](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48830116914)，结论 success，70/70 jobs 成功。
- Zero-update baseline: [48831040231](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48831040231)，结论 success，10/10 jobs 成功。
- 模型种子：17、29、43、71、101；数据种子：20261214、20261215。
- 更新预算：100、200、400、600、800、1,200、2,400；每格均从相同模型种子重新初始化，不从其他预算续训。
- 70-cell 运行脚本、事件生成器、memory 实现和 workflow 的 Git blob SHA 已与当前分支逐项比对，四项完全一致。
- 每个 cell 保持 129,600 trainable parameters；train 96 maps / 1,440 queries，OOD 32 maps / 480 queries，训练/OOD schedule、map 和 write-history hashes 不重叠。

### 完整预算结果

| Optimizer updates | Train fit cells | OOD learned exact cells | OOD learned exact mean |
|---:|---:|---:|---:|
| 100 | 0/10 | 0/10 达到 100% | 6.23% |
| 200 | 10/10 | 10/10 达到 100% | 100% |
| 400 | 10/10 | 10/10 达到 100% | 100% |
| 600 | 10/10 | 10/10 达到 100% | 100% |
| 800 | 10/10 | 10/10 达到 100% | 100% |
| 1,200 | 10/10 | 10/10 达到 100% | 100% |
| 2,400 | 10/10 | 10/10 达到 100% | 100% |

100 updates 的 10 个 OOD 单元为 0.83%–16.46%，平均 6.23%；训练 exact 平均 7.37%，0/10 通过 fit gate。200 updates 开始，全部 10 个 seed×dataset 组合的训练 exact 和 OOD learned exact 均为 100%。400 至 2,400 updates 没有进一步提升 OOD exact。

### 零更新基线与同检查点控制

10 个 zero-update 单元的 OOD learned exact 平均 0.3125%（最高 1.4583%），train exact 平均约 0.4583%。与 200 updates 的 100% OOD 形成明显差异。

抽查的 200-update 原始 Artifact（model seed 17 / dataset seed 20261214）中：
- learned content addressing：480/480 = 100%，map-macro = 100%；
- latest-slot：32/480 = 6.67%；
- first-slot：32/480 = 6.67%；
- permuted-values：38/480 = 7.92%；
- query-modulo-slot：34/480 = 7.08%；
- disabled / no-write：各 11/480 = 2.29%。
- learned 在 32/32 张 OOD map 上胜过 latest-slot；无平局、无落败。
- learned 在 4、8、16、32 facts 四组均为 100%；updated-key 64/64、untouched-key 416/416 也均为 100%。

### 预算判断

在当前发现集和 v5.1 合成任务协议中，**200 次完整训练集遍历是观测到的最小成功预算**。协议中每次 optimizer update 都先处理 96 个 map group 和 1,440 条 train query，因此 200 updates 对应约 288,000 query exposures；1,200 updates 对应 1,728,000，前者减少 83.3% 更新/曝光。

此结果不是最终预算确认。下一阶段应使用此前未见的模型种子和数据种子，将 200 updates 与 1,200-update 配对基线比较，并保留同检查点读取控制、各 fact-count/query-type 子组、checkpoint 与 hash-disjointness 检查。只有确认矩阵复现后，才能把 200 设为稳定默认预算。

**解释边界：** 这是随机化写入事件序列上的合成 byte-symbol key/value 记忆实验；overwrite writer 当前使用确定性 key-slot 精确匹配，不是学习型写地址控制。它不证明自然语言记忆、通用推理或 AGI。
