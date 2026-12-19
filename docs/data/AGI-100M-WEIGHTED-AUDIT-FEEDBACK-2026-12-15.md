# AGI-100M：人工抽审到动态配比反馈接口（2026-12-15）

## 目的

把 600 条分层人工抽审结果，转换成 `dynamic_mixture_scheduler.py` 可以直接读取的类别反馈 JSON。这个接口不自动标注，不改变语料，不解除来源审核状态，也不授予训练批准。

## 数据链

1. 从 `agi-100m-acquired-mixture-human-audit-v1` Artifact 下载 `human-audit-sample.jsonl` 和 `human-audit-report.json`。
2. 人工标注 CSV 必须以 `document_id` 连接，按 `scripts/merge_human_audit_annotations.py` 合并，保留原始正文、来源和抽样权重。
3. 先用 `scripts/evaluate_acquired_mixture_audit.py` 生成加权类别、语言、来源相关性和质量评估。
4. 再用 `scripts/build_weighted_audit_feedback.py` 生成调度器输入。

## 反馈定义

`high_or_medium_quality_rate` 是按 `primary_category`（数据进入语料时的类别）分组的设计权重估计：

- 权重来自对应 `category × source × config` 分层的 `population / sample`。
- 分子：人工质量为 high/medium，且来源相关性为 relevant/partially_relevant 的样本权重之和。
- 分母：质量和来源相关性都有明确标签的样本权重之和；irrelevant 内容仍留在分母中。
- uncertain 和空白标签不进入该比率分母，并单独反映在覆盖率中。
- 使用 Kish effective sample size 和基于该有效样本量的近似 Wilson 95% 区间报告抽样不确定性；该区间是审计估算，不等同于完整的设计型分层方差估计。
- 为防止小样本反馈剧烈改变配比，估计值按有效样本量向 0.5 收缩，默认先验强度为 20 个有效样本。当前动态调度器在 quality rate=0.5 时对权重保持中性。
- 默认至少 20 条有效标注且 Kish 有效样本量不少于 10，才输出该类别的调度器反馈；否则省略该字段，调度器按中性反馈处理。

同时报告质量单独通过率、来源相关性率、类别分配准确率、来源许可状态和分层覆盖情况。许可状态独立于内容质量，pending 不会因为高质量标签而变成 verified。

## 命令

```bash
python scripts/merge_human_audit_annotations.py \
  --sample data/audit/human-audit-sample.jsonl \
  --annotations-csv data/audit/600条人工抽审.csv \
  --output data/audit/human-audit-labeled.jsonl \
  --report data/audit/merge-report.json \
  --require-complete

python scripts/evaluate_acquired_mixture_audit.py \
  --input data/audit/human-audit-labeled.jsonl \
  --output data/audit/human-audit-evaluation.json

python scripts/build_weighted_audit_feedback.py \
  --input data/audit/human-audit-labeled.jsonl \
  --audit-report data/audit/human-audit-report.json \
  --output data/audit/weighted-mixture-feedback.json
```

将 `weighted-mixture-feedback.json` 作为阶段反馈传给 `scripts/build_mixture_schedule.py` 的 stage `feedback` 字段。反馈文件被 schedule builder 哈希并写入 stage metadata。

## 验收门槛

- sample count、分层 population、样本数量、source/config/category、sampling weight 全部与原始 audit report 一致。
- 不允许未知 document_id、重复 ID、错误标签、非正数权重或 uncertain 无备注。
- 低覆盖/低有效样本量类别不产生调度字段。
- 输出明确保留原始 acquisition run、artifact ID 和 source artifact digest，同时单独记录合并后 annotated JSONL 的 SHA-256。
- 全部输出标记为 candidate feedback，不表示来源许可已审核，不表示语料 release 或训练已批准。

## 最新人工审计状态

当前最新 sample artifact：workflow run `49501683150`，artifact ID `16861450093`，大小约 2.41 MB。报告状态是 `sample_manifest_only_pending_human_review`。样本总体为 846,685 篇文档、600 条抽样、12 个分层；所有 600 条人工标签仍为空。当前可以验证抽样、合并和反馈生成代码，但尚不能生成真实质量反馈数字。
