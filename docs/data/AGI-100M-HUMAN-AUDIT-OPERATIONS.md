# AGI-100M 人工抽审操作规程

## 目的

将 600 条分层抽样的人工判断无损合并回原始 JSONL，并生成可供加权评估器读取的数据。原始样本正文、来源信息、抽样权重和文档身份必须保持不变。

## 输入文件

- 原始样本：从 `agi-100m-acquired-mixture-human-audit-v1` Artifact 解压得到的 `human-audit-sample.jsonl`。
- 标注表：`AGI-100M-600条人工抽审工作表.xlsx`。
- 标注 CSV：在 Excel 中将第一张工作表“600条人工抽审”另存为 UTF-8 CSV。不要使用“正文”工作表导出为标注 CSV。

## 标注字段

| CSV 列 | JSONL 字段 | 允许值 |
|---|---|---|
| 人工类别 | audited_category | zh-general / en-general / math-logic / code / science-tech / books-encyclopedia / education-tutorials / other-languages / uncertain |
| 来源相关性 | audited_source_relevance | relevant / partially_relevant / irrelevant / uncertain |
| 人工语言 | audited_language | zh / en / mixed / other / uncertain |
| 人工质量 | audited_quality | high / medium / low / unusable / uncertain |
| 审核备注 | audit_notes | 自由文本 |

### 判定规则

1. 人工类别根据正文主要内容判断，不照抄预测类别，也不按来源配置直接推断。
2. 来源相关性判断正文是否符合对应数据集/配置的预期主题。
3. 人工语言按正文主体语言判断；确实混合时标记 mixed。
4. 人工质量考虑可读性、完整性、信息密度、结构和噪声。
5. 无法可靠判断时使用 uncertain，并填写原因。
6. 发现广告、SEO、伪科学、残缺文本、乱码、无关内容或重复内容时，在审核备注中记录。
7. 本次人工内容审核不等于来源许可审核；两项工作分开记录。

## 合并与评估

先安装项目开发依赖，然后运行：

```bash
python scripts/merge_human_audit_annotations.py \
  --sample /path/to/human-audit-sample.jsonl \
  --annotations-csv /path/to/600条人工抽审.csv \
  --output data/human-audit-labeled.jsonl \
  --report data/human-audit-merge-report.json
```

先允许部分标注，以便检查字段映射和合并覆盖率。全部 600 条完成后，增加 `--require-complete`：

```bash
python scripts/merge_human_audit_annotations.py \
  --sample /path/to/human-audit-sample.jsonl \
  --annotations-csv /path/to/600条人工抽审.csv \
  --output data/human-audit-labeled.jsonl \
  --report data/human-audit-merge-report.json \
  --require-complete
```

然后执行加权评估：

```bash
python scripts/evaluate_acquired_mixture_audit.py \
  --input data/human-audit-labeled.jsonl \
  --output data/human-audit-evaluation.json
```

评估器输出：
- 类别预测的加权混淆矩阵、accuracy、逐类 precision/recall/F1、macro-F1；
- 按抽样权重扩展的来源相关性、语言和质量分布；
- 未标注与 uncertain 的记录数、人口权重和覆盖率；
- 来源层级抽样数量与许可审核状态分布。

## 数据不变量

- 通过 `document_id` 连接，禁止按行号连接。
- 原始 JSONL 是正文和来源元数据的唯一权威来源。
- CSV 不允许引入未知 document_id 或重复 document_id。
- 合并过程不修改 `text`、`source`、`audit_sampling_weight`、`primary_category`。
- 任何 uncertain 标签必须有审核备注。
- 完成标注不代表语料已通过训练发布门禁。

## 当前待完成

- 600/600 条人工标注。
- 加权分类指标和来源质量分布。
- 五个数据来源的配置级许可审查。
- 隐私隔离记录复核。
- 正确语料快照上的项目合成基准污染扫描。
- 外部公开基准污染检查。
