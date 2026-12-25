# Associative Retrieval v4 实验结果审计（2026-12-11）

## 结论

v4 的 30 个实验单元完整结束，Artifact 完整性与 checkpoint 参数量检查通过；但 **30/30 个单元均未通过训练集 Exact Match=100% 的拟合门槛**。本轮不能进行架构胜负排名，也不能据此宣称 Memory B 已学会可靠的外部 Key-Value 寻址。

## 实验与产物

- Workflow Run: [48694805190](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48694805190)
- Commit: `962e84fecb235e019a1b33fa21bcdaa1399bdc80`
- Artifact: `associative-retrieval-shared-map-v4`
- Artifact ID: `16479653560`
- Artifact SHA-256: `c2ef8f9e8be18014c4e6e7c3c517028d1e4363ef4d3b9bbb434108c9be5fdb87`
- Artifact 内容：30 份 JSON 报告、30 个 checkpoint、1 份 `summary.json`，共 61 个文件。
- 全部 30 个 checkpoint 可加载，且 trainable parameter count 均为 129,600。
- 5 个候选 × 3 seeds × 2 permutation seeds = 30 cells。
- 每个 cell 训练 1,200 steps、batch size 4；训练查询 24 条、7 张训练映射表。
- 每个 cell 对 16 和 24 facts 各评估 64 张独立 OOD 映射表，每张映射表 1 条 query。
- 每个模型每种长度有 384 次 map-evaluation，但只有 **128 个唯一 map hash**：两个 permutation 各生成 64 张 map，并在三个 model seeds 间复用。不能把 384 次评估当成 384 张独立映射表。
- 每个 cell 的映射级置信区间使用 2,000 次 cluster bootstrap，cluster 数为 64。

## 聚合结果

| 模型 | Train Exact Match | OOD 16 facts | OOD 24 facts |
|---|---:|---:|---:|
| Recurrent A | 14/144 = 9.72% | 12/384 = 3.13% | 15/384 = 3.91% |
| Memory B-64 | 16/144 = 11.11% | 8/384 = 2.08% | 4/384 = 1.04% |
| Memory B-256 | 12/144 = 8.33% | 8/384 = 2.08% | 14/384 = 3.65% |
| Memory B-No-Read | 22/144 = 15.28% | 5/384 = 1.30% | 14/384 = 3.65% |
| Memory B-Shuffled | 13/144 = 9.03% | 8/384 = 2.08% | 14/384 = 3.65% |

144 条训练查询与 384 次 OOD map-evaluation，均为同一模型 6 个 seed/permutation cells 的合并计数。每张 OOD map 仅有一个 query，因此该指标估计随机映射与随机查询的联合成功率，不等价于每张映射表对所有 key 的平均检索能力。

## 随机基线

任务的目标值集合 `_VALUES` 含 32 个符号，映射值由无放回随机抽样产生。对均匀随机猜测，单次 Exact Match 基线为 **1/32 = 3.125%**。

- Recurrent A 的 OOD-16 恰为 3.125%，与随机基线一致。
- 其余模型在 OOD-16 为 1.30%–2.08%，低于随机基线。
- OOD-24 为 1.04%–3.91%，总体仍围绕随机基线附近波动。

因此，当前 OOD 结果没有展示可复现的关联检索泛化能力。

## 关键消融：外部 Memory 读取未显示稳定贡献

Memory B-256 与 Memory B-Shuffled 在两种 OOD 长度上的总 Exact Match 完全相同：

- 16 facts：均为 8/384。
- 24 facts：均为 14/384。
- 按相同 seed、permutation 和 map hash 配对后，两种长度各自均为 3 个 map-evaluation 上正常读取胜出、378 个平局、3 个 map-evaluation 上 shuffled 胜出。由于 map 在不同 model seed 间复用，这些配对评估并非全部独立。

该结果没有显示外部 memory value binding 对精确检索有稳定增益。No-Read 的训练集准确率反而最高（15.28%），但仍远未达到训练拟合门槛。

## 结果解释

1. **G1 训练拟合失败：** 30/30 cells 未达到 100% train Exact Match。训练集只有 24 条 query、7 张映射表；当前优化预算和任务设置下模型没有稳定学会训练样本。
2. **G2 OOD 未晋级：** 所有模型的 OOD Exact Match 约为 1.04%–3.91%，总体接近 3.125% 随机猜测基线；单 cell 的 map-cluster bootstrap 区间较宽，多数下界为 0。
3. **架构排序无效：** G1 未通过时，不按几百分点的 OOD 差距排出架构赢家。
4. **Memory 机制未获证实：** Memory B-256 与 shuffled 结果几乎完全重合；当前实验不支持“外部记忆读取改善了关联寻址”的结论。
5. **容量效应未隔离：** cap64 与 cap256 同时改变可保留历史长度，不能把两者差异简单解释为寻址能力差异。

## 下一轮实验

- 固定数据与协议，先做训练曝光/优化预算校准：比较 1,200、4,800 steps，并记录每个 target byte 的训练 loss 与 accuracy；达到 G1 后再跑 9,600 steps。
- 先用 Recurrent A、Memory B-256、Memory B-No-Read 三个代表模型做小规模校准；只有达到 G1 后再扩展到 5 个候选。
- 增加多条 query/map，分别报告 map 内 query 平均值和 map 间方差，避免单 query/map 将查询抽样噪声混入映射能力。
- 增加更多 permutation seeds，避免三个 model seeds 重复使用相同的两组 OOD map。
- 加入 key-value binding 破坏、映射更新、干扰密度和多跳检索专项任务。
- Memory 机制的主张必须由正常读取显著优于 shuffled 与 no-read 的配对结果支持。

**状态：v4 实验数据已完整审计；没有候选通过 G1；OOD 结果接近随机基线；不发布模型排名，不宣称关联记忆能力已验证。**


## 2026-12-13 同协议复跑

- Workflow: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48965301920
- Commit: `371186cacc878d1c417c4df0f10e03ce86f6ef57`
- Artifact: `associative-retrieval-shared-map-v4`，ID `16615295741`，大小 14,616,170 bytes，SHA-256 `eef96f11daf1b49189655041831ee4eb48a75613257c8dff61dd49aaae00236e`。
- 协议：5 个变体 × 3 个初始化 seeds（17/29/43）× 2 个 permutation seeds（101/202）= 30 cells；每 cell 1,200 steps、batch 4、learning rate 0.001、24 条 train query；每种 OOD map 长度 64 张表、每表 1 条 query；全部模型均为 129,600 trainable parameters。
- 30/30 cells 的 train exact match 均未达到 100% 拟合门槛，所有变体 train-fit gate passed cells = 0。

| Variant | Train exact | OOD 16 facts | OOD 24 facts |
|---|---:|---:|---:|
| Recurrent A | 14/144 = 9.72% | 12/384 = 3.13% | 15/384 = 3.91% |
| Memory B-64 | 16/144 = 11.11% | 8/384 = 2.08% | 4/384 = 1.04% |
| Memory B-256 | 12/144 = 8.33% | 8/384 = 2.08% | 14/384 = 3.65% |
| Memory B-No-Read | 22/144 = 15.28% | 5/384 = 1.30% | 14/384 = 3.65% |
| Memory B-Shuffled | 13/144 = 9.03% | 8/384 = 2.08% | 14/384 = 3.65% |

32 个候选值下的均匀猜测基线为 3.125%。本次 OOD 结果整体仍在随机基线附近；Recurrent A 的 OOD-16 为 3.125%，其余各模型结果约为 1.04%–3.91%。由于 G1 train-fit gate 全部失败，不进行架构排序，也不将不同 seed/permutation 下的少量百分比差距解读为有效泛化。

**复跑决策：** 当前 1,200-step 训练配方仍无法拟合这组 24-query shared-map 训练任务。下一步应停在 G1，先拆分优化预算、训练集地图数量和每张地图查询覆盖率，做训练拟合曲线；只有通过 G1 后才评估 OOD 映射泛化。不要继续横向扩展同配方候选架构。
