# AGI-100M 采集混合物人工审核评分

## 当前接口差异

`audit_acquired_mixture.py` 按 `primary_category × source_id × config` 抽样，人工填写：

- `audited_category`
- `audited_source_relevance`
- `audited_language`
- `audited_quality`
- `audit_notes`

旧版 `evaluate_corpus_labels.py` 面向 `audit_corpus.py` 的 `predicted_language/domain` 与 `audited_language/domain` 字段，不能直接评分采集混合物审核包。两种审核包的字段契约不同，不能把旧版评估器直接套在新审核包上。

## 生成审核包

合并本 PR 后，在 GitHub Actions 中运行 `AGI-100M acquired mixture human-audit sampling`，参数：

- `source_run_id`: `48792598391`
- `per_stratum`: `50`
- `seed`: `20261212`

workflow 上传的 Artifact 名称为 `agi-100m-acquired-mixture-human-audit-v1`，其中审核文件名为 `human-audit-sample.jsonl`，报告文件名为 `human-audit-report.json`。下载 Artifact 后，将审核 JSONL 放到仓库工作目录的 `data/audit/human-audit-sample.jsonl`，完成人工标注后再评分。

## 标注口径

`audited_category` 必须使用以下八个机器可读值之一，保持大小写和连字符一致：

- `zh-general`：以中文为主的一般知识、说明文和通用文本。
- `en-general`：以英文为主的一般知识、说明文和通用文本。
- `math-logic`：数学题、证明、推导、逻辑题及其解答。
- `code`：以可执行代码、程序片段或编程技术内容为主体。
- `science-tech`：科学研究、工程技术、论文及专业技术内容。
- `books-encyclopedia`：百科条目、书籍正文和参考性长篇内容。
- `education-tutorials`：课程、教学材料、教程和学习指导。
- `other-languages`：主体语言不属于中文或英文的内容。

其余字段采用统一标签，避免同义词导致统计碎片化：

| 字段 | 允许值 | 判定口径 |
|---|---|---|
| `audited_source_relevance` | `relevant`, `partially_relevant`, `irrelevant`, `uncertain` | 内容是否符合该来源/配置预期主题 |
| `audited_language` | `zh`, `en`, `mixed`, `other`, `uncertain` | 按正文主要语言判断；多语言实质混合记 mixed |
| `audited_quality` | `high`, `medium`, `low`, `unusable`, `uncertain` | 综合可读性、完整性、信息密度和噪声程度 |

标注时以正文为主，不以来源名称、文件路径或预测类别代替内容判断。短文本、残缺文本、语言无法判定或类别边界不清时使用 `uncertain`，并在 `audit_notes` 写明原因。对混合主题内容，按主要信息目的归类；不能确定主要目的时标记 `uncertain`。每条记录独立标注，不从同一分层的其他样本推断。

## 评分命令

```bash
python scripts/evaluate_acquired_mixture_audit.py \
  --input data/audit/human-audit-sample.jsonl \
  --output data/audit/human-audit-metrics.json
```

## 输出内容

1. `audited_category` 对 `primary_category` 的抽样权重校正混淆矩阵。
2. Accuracy、逐类 Precision/Recall/F1、Macro-F1 和加权覆盖率。
3. 来源相关性、人工语言、人工质量标签的未加权与权重校正分布。
4. 按来源汇总样本数、代表总体权重和许可证审核状态。
5. 空白、`uncertain`、缺少预测标签的独立排除统计。

抽样权重来自 `audit_acquired_mixture.py` 的类别×来源×配置分层总体数/样本数。加权指标只代表本次固定采集快照，不代表其他数据版本。

## 边界

该评分器只消费人工填写后的审核包，不执行自动标签、不判定许可证、不改变原始数据，也不生成训练批准结论。审核包生成和人工标注仍是独立步骤；只有完成标注并生成评分报告，才算完成人工审核闭环。


## 2026-12-13 抽审样本与采集库存口径对齐

采集 Artifact 的汇总审计同时处理 `prior/raw` 与 `expansion` 两组 JSONL，并按八类优先级、文件名顺序处理。旧版抽审工作流只扫描 `expansion`，不能代表完整 848,835 篇去重后候选库存。本次已修正：

1. `audit_acquired_mixture.py --dedupe-exact` 新增与采集汇总完全一致的规范化：Unicode NFKC + 连续空白折叠后计算 SHA-256。
2. 输入排序复用采集工作流的八类优先级和文件名顺序；`prior/raw` 与 `expansion` 同名文件时保留 prior 优先级，匹配汇总阶段的稳定排序。
3. 抽样前排除八类之外的记录，匹配汇总脚本只统计目标八类的行为。
4. 审计报告新增去重开启状态、规范化方式、重复文档数、跨类别重复数、范围外排除数。
5. `audit-acquired-mixture.yml` 现在同时扫描 `prior/raw` 和 `expansion`，调用 `--dedupe-exact`，并在上传前强制断言：
   - 抽样总体文档数等于 `expansion-audit.json.unique_exact_documents`；
   - 去重数量等于 `exact_duplicate_documents_removed`；
   - 跨类别去重数量等于 `cross_category_exact_duplicates_removed`。
6. 新增测试覆盖同类别重复、跨类别重复、NFKC 等价文本、范围外记录排除和确定性分层权重。

固定源库存：
- Acquisition workflow run: `48792598391`
- Artifact: `agi-100m-mixture-expansion-v1`, ID `16527101645`
- Artifact SHA-256: `c0c481cd89c2e0e0280f843556f884e4b9003056c5e3bd2bfc0dd2e98b73adca`
- 汇总唯一文档：848,835；精确重复删除：10,463；跨类别重复删除：0。
- 源 Artifact 当前仍未过期，过期时间为 2026-12-25 13:42:51 UTC。

**执行状态（历史记录，已被下方 2026-12-13 更新取代）：** 初次写入工作流后尚未生成 Artifact；随后 run `49058005068` 成功生成 600 条人工抽审包，当前实际结果见下方 2026-12-13 小节。


## 2026-12-13 实际抽审包已生成

- Acquisition source workflow: [48792598391](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48792598391)
- Human audit workflow: [49058005068](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49058005068)，结论 success。
- Artifact: `agi-100m-acquired-mixture-human-audit-v1`，ID `16651764467`，大小 2,409,227 bytes。
- Artifact SHA-256: `263a81486537ac4af9c3796aa849b43461f79700c8bc7eef30caf10128d5858a`。
- 抽审报告与采集端汇总严格一致：总体 848,835 篇；精确重复删除 10,463；跨类别重复 0；范围外记录排除 0。
- 样本 600 条，12 个 `category × source × config` 分层，每层 50 条。类别样本数：zh-general 50、en-general 50、math-logic 200、code 50、science-tech 100、books-encyclopedia 50、education-tutorials 50、other-languages 50。
- 五个来源均在样本中出现；所有来源的 `license_review_status` 仍是 `pending`。
- 600 条 `audited_category`、`audited_source_relevance`、`audited_language`、`audited_quality` 标签均未填写。此 Artifact 是已经生成的人工标注包，不是人工审核完成报告。
- 报告 provenance 绑定到源 run `48792598391`、源 artifact ID `16527101645` 和其 SHA-256，便于后续复核与回传。


## 2026-12-14 source candidate pilot status

The six-source Chinese/science candidate pilot and its first partial execution are documented in AGI-100M-CHINESE-SOURCE-CANDIDATE-PILOT-2026-12-14.md. The six-source pilot is distinct from the successful human-audit artifact generated from the earlier eight-category acquisition snapshot. Do not merge their counts, samples or provenance.


## 2026-12-14 provenance-correct human audit sample

- Run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/49209344807
- Source acquisition run: `49206377731`
- Source artifact: `agi-100m-mixture-expansion-v1`, ID `16714964372`, digest `sha256:f891afd98e4845ebe58f5fc1e93eb3ad38800a220a64258c243b405fc6d407c8`.
- Unique document population: 846,685.
- Human review sample: 600 documents across 12 strata.
- Exact duplicates removed by the audit sampler: 10,463.
- Uploaded audit package (canonical latest run `49209683683`): ID `16716326824`, 2,409,791 bytes, digest `sha256:404bcfa4f2ab112d7ca578a6a8c0e931e82afd0d877d932d9a4d1308fef442d3`. An earlier duplicate run `49209344807` from the same verified source produced the same 600-row/12-stratum population totals.

The earlier run `49208582634` used the legacy default source run `48792598391` and is not the human-audit package for the 11-shard expansion. The default source-run ID in the workflow has now been changed to `49206377731` and the new report's `source_provenance` fields are bound to the source run, source head SHA and artifact digest.

Labels remain blank until reviewers annotate the sample. Sample generation, source provenance and stratum coverage do not constitute a completed human quality assessment.
