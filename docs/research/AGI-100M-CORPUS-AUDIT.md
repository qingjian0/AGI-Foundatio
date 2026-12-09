# AGI-100M 语料人工审计操作

对过滤后的 train/validation/test JSONL 按当前启发式语言与领域标签分层抽样。抽样脚本固定随机种子，并记录输入文件 SHA-256、各层总体量与抽样量。

```bash
python scripts/audit_corpus.py \
  --input data/filtered/train.jsonl data/filtered/validation.jsonl data/filtered/test.jsonl \
  --output data/audit/audit-sample.jsonl \
  --report data/audit/audit-report.json \
  --per-stratum 50 \
  --seed 17
```

人工审核时只填写 `audited_language`、`audited_domain` 和 `audit_notes`，保留 `predicted_*` 字段以便计算混淆矩阵。无法判断时填写 `uncertain`，不要强行归类。

当前版本输出可复现抽样清单，不会自动训练分类器，也不会把启发式标签冒充人工真值。建议先对每个非空层抽取最多 50 条；小层全量抽样。审核完成后再统计逐类 precision/recall/F1 与混淆矩阵，并决定是否替换规则分类器。


## 评分人工标签

完成 JSONL 人工标注后运行：

```bash
python scripts/evaluate_corpus_labels.py \
  --input data/audit/audit-sample.jsonl \
  --output data/audit/audit-metrics.json
```

报告分别给出 language/domain 的 accuracy、逐类 precision/recall/F1、macro-F1 和混淆矩阵。混淆矩阵行是真实人工标签、列是启发式预测标签。未标注、标记为 `uncertain` 或缺少预测标签的记录不计入分类分数，而是单独计入排除原因；报告同时给出可评分覆盖率。所有指标只代表本次抽样，不外推到完整语料。
