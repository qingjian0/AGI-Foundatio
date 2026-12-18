# F0/F1/F2 三种子训练与 OOD 评测结果（2026-12-18）

## 1. 实验范围

本报告记录 PR #46 分支 `research/top30-unified-research-v01` 上已完成的两次 F0/F1 配对训练及 F1/F2 评测工作流：

- Run A：`49967398696`，artifact `17083047714`
- Run B：`49967398681`，artifact `17083415015`
- 两次运行均为 HIE-005，seeds = 17/29/43，400 optimizer steps/seed，batch size 16，AdamW，learning rate 0.001，context length 512。
- 每个 seed 使用 288 个训练样本；验证和五个 OOD split 各 288 条，均为 144 answerable + 144 unknown。
- F0 参数量 132,848；F1/F2 参数量 126,978。F2 不增加可训练参数。
- 数据集契约通过：assignment 训练/测试键值对无交集、unseen-value 无交集、训练与 held-out unknown query vocab 不重叠、Format OOD 与 Assignment OOD 语义一致；符号 oracle 在全部 split 上为 100%。

这是一组合成检索机制实验，不是自然语言预训练，也不是 97.6M AGI-100M 基础模型训练。

## 2. 主结果：Run A（49967398696）

下表为三个 seed 的均值。EM 均按每个 split 的 288 条样本计算；Answerable EM 只计算 144 条可回答样本。F2 的 Gated EM 使用 validation-only 校准的 answerability threshold。

| OOD split | F1 Raw EM | F1 Answerable EM | F2 Answerable EM | F2 Gated EM | F2 False-Unknown Rate |
|---|---:|---:|---:|---:|---:|
| Assignment | 32.52% | 6.25% | 100.00% | 99.88% | 0.00% |
| Key ID | 36.57% | 4.17% | 100.00% | 89.70% | 18.52% |
| Key Prefix | 45.02% | 6.02% | 100.00% | 80.32% | 39.12% |
| Unseen Value | 29.28% | 0.00% | 100.00% | 99.54% | 0.00% |
| Alternate Format | 38.54% | 3.94% | 100.00% | 99.88% | 0.00% |

其他观察：

- F1/F2 的 slot localization accuracy 在所有 split、所有 seed 上均为 100%。模型选中事实槽的能力与最终答案生成能力明显分离。
- F1 的自回归字节生成几乎没有学会正确输出值；即使定位正确，answerable exact match 仍接近 0。
- F2 对选中槽执行原始 UTF-8 source-span copy，answerable exact match 在全部五类 OOD 上均为 100%。这是当前实验最明确的正向结果。
- F2 的主要短板转移到 answerability routing：Key ID 和尤其 Key Prefix OOD 的 false-unknown rate 较高。新前缀场景下，平均 39.12% 的 answerable 样本被拒答，导致 Gated EM 降至 80.32%。

## 3. Raw EM 的解释

评测器为了单独测量未门控生成，在调用 `generate()` 时使用 `answerable_threshold=0.0`，随后再使用 validation-only threshold 计算 gated prediction。因此：

- F2 的 Raw EM 固定约 50%，不是复制答案只有 50% 正确。
- F2 的 Raw unknown exact match 为 0%，因为未门控时 unknown 样本也会复制某个事实槽。
- 判断 F2 应使用 Answerable EM、Gated EM、False-Accept Rate、False-Unknown Rate 和 Balanced Accuracy；不能单独用 Raw EM 评价 F2。

## 4. 重复运行核验

Run B（49967398681）复跑了相同 seeds 和数据契约。F2 的三个 seed 均保持 100% answerable EM。五类 OOD 的平均 Gated EM：

| OOD split | Run A | Run B |
|---|---:|---:|
| Assignment | 99.88% | 99.88% |
| Key ID | 89.70% | 86.57% |
| Key Prefix | 80.32% | 73.73% |
| Unseen Value | 99.54% | 98.96% |
| Alternate Format | 99.88% | 99.88% |

两次运行的 per-seed manifest、paired sample schedule 和初始状态哈希相同，但 loss trace 与 final state 哈希并非逐位相同。因此当前证据支持结果趋势复现，不支持 bitwise deterministic replay。后续需保留运行器版本、commit SHA、PyTorch/BLAS 环境和完整训练 trace，并单独定位微小数值漂移。

## 5. 晋级结论

- **F2 作为合成事实检索任务的精确复制解码机制：通过初步机制验证。** 在当前固定数据契约和三个 seed 上，选中正确槽后可精确复制值字节。
- **Answerability router：部分通过。** Assignment、Unseen Value、Alternate Format 表现较强；Key ID 有退化，Key Prefix 退化更明显。
- **F1 自回归答案生成：未通过。** 定位准确但生成值准确率很低。
- **HIE-005 / F0-F1-F2 作为 AGI 架构或原生基础模型：不晋级。** 这项实验不包含自然语言能力、因果推理、跨任务泛化或 97.6M 参数预训练证据。

## 6. 下一轮执行门

1. 增加 F0 在同一验证/OOD 样本上的生成评测，形成真正完整的 F0 vs F1 vs F2 对照；F0 不应只比较训练 loss。
2. 对 answerability router 做 Key Prefix 专项诊断：检查 query-key 编码、前缀不变性、margin 特征和 threshold 校准；增加前缀变化训练/验证拆分。
3. 做 router 消融：仅 slot loss、仅 route loss、联合 loss；固定 seed、manifest、sample schedule 和训练预算。
4. 加入自然中文、英文、代码、数学样本的事实检索任务，保持训练/测试实体和值严格隔离。
5. 所有门槛通过后，才把机制并入 97.6M 原生模型训练方案；不能把 126,978 参数机制实验写成 AGI-100M 预训练完成。

## 7. 可复核产物

- Run A：<https://github.com/qingjian0/AGI-Foundatio/actions/runs/49967398696>
- Run A artifact：<https://github.com/qingjian0/AGI-Foundatio/actions/runs/49967398696/artifacts/17083047714>
- Run B：<https://github.com/qingjian0/AGI-Foundatio/actions/runs/49967398681>
- Run B artifact：<https://github.com/qingjian0/AGI-Foundatio/actions/runs/49967398681/artifacts/17083415015>
- PR #46：<https://github.com/qingjian0/AGI-Foundatio/pull/46>
