# AGI-100M 语料配比再平衡计划 — 2026-12-12

## 结论

最新扩充 workflow 的汇总日志显示，按项目固定的 2B Token 配额计算，去除精确重复后获得 1,211,916,495 tokens、848,835 篇唯一文档，八个类别均非空。整体覆盖率为 60.60%，但类别分布严重偏斜。该结果是 acquisition expansion audit，不是通过发布门禁的训练集。

来源：[AGI-100M mixture acquisition run 48792598391](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48792598391)。

## 按类别的实际数据

| 类别 | 实际 Token | 目标 Token | 实际占比 | 目标完成率 |
|---|---:|---:|---:|---:|
| zh-general | 79,813,135 | 640,000,000 | 6.59% | 12.47% |
| en-general | 108,544,337 | 360,000,000 | 8.96% | 30.15% |
| math-logic | 534,713,359 | 200,000,000 | 44.12% | 267.36% |
| code | 154,677,095 | 240,000,000 | 12.76% | 64.45% |
| science-tech | 49,143,730 | 200,000,000 | 4.06% | 24.57% |
| books-encyclopedia | 90,232,437 | 160,000,000 | 7.45% | 56.40% |
| education-tutorials | 104,882,957 | 100,000,000 | 8.65% | 104.88% |
| other-languages | 89,909,445 | 100,000,000 | 7.42% | 89.91% |
| **合计** | **1,211,916,495** | **2,000,000,000** | **100%** | **60.60%** |

精确重复删除 10,463 篇，跨类别精确重复为 0。该 workflow 的审计不等于近重复、语义重复、质量、隐私或许可审查。

## 配额缺口测算

对照每类固定目标：

- 目标不足类别的追加量合计：1,127,679,821 tokens。
- 超过配额的现有 Token 合计：339,596,316 tokens。
- 若按类别配额下采样过量类别，达到 2B 总预算所需净增长：788,083,505 tokens。

数学类多出 334,713,359 tokens；教育教程多出 4,882,957 tokens。其余类别均未达到各自目标。这里的“下采样”仅是预算算术，不是已执行的数据删除决定。

## 当前不能晋级训练的原因

1. 采集 workflow 将类别作为来源配置标签使用，尚未证明每条文档都符合该语义类别。
2. 旧版语料抽样报告发现 zh|code 的 8/8 样本均为误分类；该结果属于旧版启发式标签集，不能直接当作新扩充语料的分类器指标。
3. 旧版 mixed|general 抽样的 50 条中至少 18 条成人产业相关内容，表明当前通用质量分数和基础隐私正则扫描不足以完成内容分层。
4. 当前扩充审计仅报告精确重复；没有给出该扩充候选的完整近重复、隐私复核、人工质量审计和基准污染审计。
5. 来源许可状态仍为 pending。Hub 数据集卡的数据库许可声明不能自动替代子来源和内容级权利审查。

旧版人工抽查：[Preliminary corpus spot audit](AGI-100M-PRELIMINARY-CORPUS-SPOT-AUDIT-2026-12-11.md)。

## 下一阶段执行顺序

### Gate D1 — 来源与数据身份

- 每个 shard 固定 dataset/config/revision、下载时间、原始文件 SHA-256、来源 URL 和声明许可。
- 建立 config 级来源审查表；不得把同一数据集的单一许可证标签推广到所有子来源内容。
- 对来源状态仍为 pending 或 unknown 的 shard 单独隔离，不进入可训练 manifest。

### Gate D2 — 文档质量与类别审计

- 以类别、来源、语言分层抽样，使用固定随机种子。
- 人工标注语言、主题类别、代码真实性、成人/低质/重复/污染标记。
- 报告扩展权重、混淆矩阵、逐类 precision/recall/F1 和覆盖率。
- 把 computer-science/algorithm 与 code 分开；类别不能只由关键词触发。

### Gate D3 — 语料净化与再平衡

- 在 D1/D2 通过后重新计算每个类别的真实 Token 数。
- 先输出文档级采样清单，不覆盖原始 artifact。
- 采用来源感知、文档级确定性下采样；为缺口类别补充通过审查的来源。
- 对 train/validation/test 做来源和近重复隔离，重新计算 SHA-256、文档数和 Token 数。

### Gate D4 — Tokenizer 与训练准备

- 在冻结的 train 文档上比较 16K/24K/32K SentencePiece。
- validation/test 不参与 tokenizer 训练。
- 独立报告 bytes/token、序列长度分布、byte fallback 和验证 bits-per-byte。
- 冻结 tokenizer、三个 split、配置和代码 SHA 后，才进入 10M Token GPU pilot。

## 自动化配比报告工具

新增 scripts/plan_mixture_rebalance.py，读取 acquisition audit JSON，输出每类缺口、超额、目标完成率、总体覆盖率和净增长测算。该脚本只做整数算术，不改写文档、不批准来源，也不把类别标签视为已验证事实。

运行：

    python scripts/plan_mixture_rebalance.py --input expansion-audit.json --output mixture-rebalance-plan.json

## 决策

当前阶段的主任务从“继续堆数据”切换为“来源审核、类别审计和 token 配额再平衡”。1.212B Token 是采集规模指标，不是训练集验收结果。正式 97.632M 参数预训练和 10M Token GPU pilot 继续等待冻结语料门禁。


## 2026-12-12 工程接口升级

配比规划器已扩展为 v2：

- 同时兼容旧版每类 `target_tokens` 和采集审计中的 `target_weight` / `actual_tokens_with_eos`。
- 支持按总预算使用最大余数法生成整数配额；旧版显式类别配额仍保留，并单独报告类别配额与总预算是否一致。
- 编码文档索引新增 `primary_category`、`content_sha256`、source/config/revision、来源许可状态和文档 URL。
- 文档选择器按类别配额执行确定性哈希排序，只读取 `split=train`，只选择完整文档，并严格保证每类选中 Token 不超过配额。
- 选择报告记录输入索引 SHA-256、审计报告 SHA-256、Seed、各类文档数、选中 Token、未填满预算和总体覆盖率。

选择器输出状态固定为 `document_selection_manifest_only_not_training_approval`。它不会改写源 shards，也不会物化训练张量。

示例：

    python scripts/plan_mixture_rebalance.py \
      --input expansion-audit.json \
      --document-index train.docs.jsonl \
      --training-budget 2000000000 \
      --selection-output selected-documents.jsonl \
      --selection-report document-selection-report.json \
      --seed 20261212

### 仍需完成的验证

1. 最新 Foundation CI 必须覆盖旧版配额兼容、最大余数法、文档选择确定性、train-only、预算不超限和索引元数据测试。
2. 真实全量 train 文档索引尚未生成，因此目前没有真实 2B 文档选择清单。
3. 当前类别标签仍需独立人工抽样审计；稳定标签不等于已经验证的语义分类。
4. 来源许可、隐私、质量和 benchmark contamination 门禁仍独立于配额规划器。


## 2026-12-13 规模化选择器与回归修复

- 选择器 CLI 改为临时 SQLite 磁盘表 + category/priority/record_id/ordinal 确定性索引，不再把所有候选文档保存在 Python list 中。
- 输入按 500 行批次写入 SQLite；完成索引后按顺序逐行扫描并流式写出 selected-documents JSONL。
- 选择报告升级为 agi100m-document-selection-v2，新增 selected_manifest_sha256 和 selection_engine，明确使用 sqlite_external_sort、500 行批次和无全量 Python 候选列表。
- 输出与报告先写入目标目录临时文件，再原子替换目标文件；临时 SQLite 数据库在任务结束后清理。
- select_documents() 保留小规模调用兼容性，但会在返回时把清单读入内存；真实大规模运行必须使用 CLI 所走的 select_documents_to_files() 流式路径。
- 修复 Foundation CI 唯一失败用例的哈希预期：索引的 fallback content hash 按 text.strip() 规范化正文计算，而不是保留首尾空白。
- 新增 SQLite 流式选择与兼容包装输出一致性测试。

### 规模化边界

SQLite 将排序数据移出 Python 堆内存，但会占用临时磁盘空间；真实 848,835 文档运行前仍需检查 runner 可用磁盘、索引 JSONL 大小和单条文档最大尺寸。该改造尚未在真实全量索引上进行内存/磁盘/耗时基准测试，也未生成真实选择清单。

## 2026-12-13 配额缺口拆分：不能用总量缺口代替类别补采量

根据 run 48792598391 的真实 expansion-audit：

| 类别 | 2B 目标 Token | 当前 Token | 类别还需补采 | 超出目标 |
|---|---:|---:|---:|---:|
| 中文通用 | 640,000,000 | 79,813,135 | 560,186,865 | 0 |
| 英文通用 | 360,000,000 | 108,544,337 | 251,455,663 | 0 |
| 数学逻辑 | 200,000,000 | 534,713,359 | 0 | 334,713,359 |
| 代码 | 240,000,000 | 154,677,095 | 85,322,905 | 0 |
| 科学技术 | 200,000,000 | 49,143,730 | 150,856,270 | 0 |
| 书籍百科 | 160,000,000 | 90,232,437 | 69,767,563 | 0 |
| 教育教程 | 100,000,000 | 104,882,957 | 0 | 4,882,957 |
| 其他语言 | 100,000,000 | 89,909,445 | 10,090,555 | 0 |
| **合计** | **2,000,000,000** | **1,211,916,495** | **1,127,679,821** | **339,596,316** |

关键恒等关系：
- 库存净总量缺口 = 2,000,000,000 - 1,211,916,495 = **788,083,505**。
- 需要类别定向补采 = 各类别 max(目标-现有, 0) 之和 = **1,127,679,821**。
- 需要从超配类别下采样/剔除 = 各类别 max(现有-目标, 0) 之和 = **339,596,316**。
- 目标配额封顶后，当前库存可直接计入目标 mixture 的 token 总量只有 **872,320,179**。

因此，采集工作按类别缺口排序，不按 788M 的全局净缺口排序。最大优先级是中文通用（560.2M）、英文通用（251.5M）和科学技术（150.9M），其次代码（85.3M）、书籍百科（69.8M）和其他语言（10.1M）；数学与教育教程在当前预测标签下暂不追加。

以上仍基于采集脚本的 primary_category 预测标签，并非人工复核后最终配额。600 条人工抽审包尚待标注；类别纠错、质量淘汰、许可证和隐私审查会改变可用 Token 数，必须重新生成审计并再计算配额。
