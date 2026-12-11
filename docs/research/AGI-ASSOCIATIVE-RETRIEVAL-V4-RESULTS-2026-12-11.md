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
- 每个 cell 对 16 和 24 facts 各评估 64 张独立 OOD 映射表，每张映射表 1 条 query；每个模型累计每种长度 384 张映射表。
- 每个 cell 的映射级置信区间使用 2,000 次 cluster bootstrap。

## 聚合结果

| 模型 | Train Exact Match | OOD 16 facts | OOD 24 facts |
|---|---:|---:|---:|
| Recurrent A | 14/144 = 9.72% | 12/384 = 3.13% | 15/384 = 3.91% |
| Memory B-64 | 16/144 = 11.11% | 8/384 = 2.08% | 4/384 = 1.04% |
| Memory B-256 | 12/144 = 8.33% | 8/384 = 2.08% | 14/384 = 3.65% |
| Memory B-No-Read | 22/144 = 15.28% | 5/384 = 1.30% | 14/384 = 3.65% |
| Memory B-Shuffled | 13/144 = 9.03% | 8/384 = 2.08% | 14/384 = 3.65% |

这里的 144 条训练查询与 384 张 OOD 映射表，均为同一模型 6 个 seed/permutation cells 的合并计数。每张 OOD map 仅有一个 query，因此该指标估计随机映射与随机查询的联合成功率，不等价于每张映射表对所有 key 的平均检索能力。

## 关键消融：外部 Memory 读取未显示稳定贡献

Memory B-256 与 Memory B-Shuffled 在两种 OOD 长度上的总 Exact Match 完全相同：

- 16 facts：均为 8/384。
- 24 facts：均为 14/384。
- 按相同 seed、permutation 和 map hash 配对后，两种长度各自均为 3 个 map 上正常读取胜出、378 个平局、3 个 map 上 shuffled 胜出。

该结果没有显示外部 memory value binding 对精确检索有稳定增益。No-Read 的训练集准确率反而最高（15.28%），但仍远未达到训练拟合门槛。

## 结果解释

1. **G1 训练拟合失败：** 30/30 cells 未达到 100% train Exact Match。训练集只有 24 条 query、7 张映射表；当前优化预算和任务设置下模型没有稳定学会训练样本。
2. **G2 OOD 未晋级：** 所有模型的 OOD Exact Match 约为 1.04%–3.91%，且单 cell 的 map-cluster bootstrap 区间较宽，多数下界为 0。
3. **架构排序无效：** G1 未通过时，不按几百分点的 OOD 差距排出架构赢家。
4. **Memory 机制未获证实：** Memory B-256 与 shuffled 结果几乎完全重合；当前实验不支持“外部记忆读取改善了关联寻址”的结论。
5. **容量效应未隔离：** cap64 与 cap256 同时改变可保留历史长度，不能把两者差异简单解释为寻址能力差异。

## 下一轮实验

- 固定数据与协议，先做训练曝光/优化预算校准：比较 1,200、4,800、9,600 steps，并记录每个 target byte 的训练 loss 与 accuracy。
- 先用 Recurrent A、Memory B-256、Memory B-No-Read 三个代表模型做小规模校准；只有达到 G1 后再扩展到 5 个候选。
- 增加多条 query/map，分别报告 map 内 query 平均值和 map 间方差，避免单 query/map 将查询抽样噪声混入映射能力。
- 加入 key-value binding 破坏、映射更新、干扰密度和多跳检索专项任务。
- Memory 机制的主张必须由正常读取显著优于 shuffled 与 no-read 的配对结果支持。

**状态：v4 实验数据已完整审计；没有候选通过 G1；不发布模型排名，不宣称关联记忆能力已验证。**
