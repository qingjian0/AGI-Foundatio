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


## 冻结语料版本与发布验收

过滤时为语料指定稳定 ID 和版本号，manifest 会记录三个 split 的 SHA-256 与记录数：

```bash
python scripts/filter_split_corpus.py \
  --input raw/source-a.jsonl raw/source-b.jsonl \
  --source-metadata corpus/source-metadata.json \
  --dataset-id agi100m-curated-mix \
  --dataset-version 2026-12-10-v1 \
  --output-dir data/filtered/v1

python scripts/validate_corpus_release.py \
  --manifest data/filtered/v1/manifest.json \
  --split-dir data/filtered/v1 \
  --report data/filtered/v1/release-validation.json
```

发布门禁检查 dataset ID/version、每个来源的 source ID/URL、license/license URL、采集日期、审核人及 `license_review_status=verified`；并逐个校验 train/validation/test 文件存在、非空、SHA-256 和记录数与 manifest 一致。门禁失败返回非零退出码。这里的 `verified` 是来源登记者的审核声明，不是脚本对外部许可条款的自动法律判定。

真实数据发布前，必须由数据负责人填入真实来源与审查记录；示例 fixture、合成样本和 `example.invalid` 来源不得作为正式语料版本。


## 来源登记预检

复制 `corpus/source-metadata.example.json` 为本地 `corpus/source-metadata.json`，逐个来源填写稳定 ID、数据集页面、精确许可标识与许可文本链接、条款链接、采集日期和归属信息。未完成审查时保留 `license_review_status: pending`，不要预先填写 verified。

运行结构预检：

```bash
python scripts/validate_source_registry.py \\
  --metadata corpus/source-metadata.json \\
  --input raw/source-a.jsonl raw/source-b.jsonl \\
  --report data/source-registry-validation.json
```

预检会核对必填字段、URL格式、日期格式、source_id 唯一性、每个输入文件的来源映射，以及 verified 状态下的审核人字段。它不判断许可是否允许模型训练；该判断仍需基于对应数据集版本的实际许可与条款完成人工审查。
