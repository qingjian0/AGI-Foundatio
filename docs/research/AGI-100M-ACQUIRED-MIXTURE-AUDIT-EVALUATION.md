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
