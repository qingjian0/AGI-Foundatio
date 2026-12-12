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

## 评分命令

```bash
python scripts/evaluate_acquired_mixture_audit.py \\
  --input data/audit/human-audit-sample.jsonl \\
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
