# AGI-100M 合成基准污染筛查结果与 CI 修复记录（2026-12-13）

## 合成基准污染筛查

GitHub Actions run: `49098948733`  
Job: `exact-screen`  
Artifact: `agi-100m-synthetic-contamination-screen`（ID `16671256045`）

筛查对象：
- 冻结语料 workflow run：`48709244802`
- split：`train`
- 训练文档：1,507,332
- 基准样本：2,711
- 基准生成器：`agi_ai.benchmark.build_suite`
- seeds：17、29、43
- 每任务/每 split/每 seed 样本数：256
- 训练 split SHA256：`6df4094d2bd16f8adb948ddbca2d33a6b58f75d08d031c4746d7ecb64278c672`
- 基准 SHA256：`14154d272c64adf42c74c6fea84525605d6e1864de9c08c83a8c66308497a50a`

结果：
- 规范化精确匹配：0 条 flagged。
- 8-token/字符 shingle containment，阈值 0.8：0 条 flagged。
- 两份报告均无 findings。

解释边界：
这只证明当前训练 split 未命中项目自动生成的 2,711 条合成基准提示词。它不是对外部公开基准集合的全面检查，也不能排除改写、语义泄漏或提示词变体。筛查器只标记候选，不删除或修改语料。

## Foundation CI 结果

Workflow run：`49099644051`，job：`test`。

已通过：
- Python 测试套件。
- 两个基础候选模型 smoke train。
- 认知任务候选 smoke train。
- 多 seed 实验编排器 smoke test。
- 确定性语料过滤和 split smoke test。
- JSONL tokenizer 与文档感知编码 smoke test。
- AGI-100M 预训练、checkpoint 和 resume smoke test。
- raw-int32 token storage 与 manifest 校验 smoke test。

失败项只有 Ruff lint，报告三个问题：
1. `scripts/merge_human_audit_annotations.py` 中错误类型应使用 TypeError。
2. uncertain 标签校验存在可合并的嵌套 if。
3. `tests/test_merge_human_audit_annotations.py` 存在未使用的 json import。

上述三项已在后续提交修复；同时复核并修正了 uncertain 标签校验块的缩进。修复提交：
- `95a79337083eedf1f44a6a900d6a41bee3b192d7`
- `b3b7cbbaf15507c03f67fd1ddbcb6cd0f99cbfaa`
- `36a80c38f5dd3d3f967ae90f2f22309cd6d911f6`

截至本报告生成时，修复后的新 CI 运行尚未出现，因此不能把 lint 修复宣称为 CI 已通过。需等待下一次针对最新分支 HEAD 的验证。

## 重要限制

污染筛查通过不等于数据集已 release-ready。现有五个来源许可审核仍全部 pending；600 条人工抽审也尚未收到完整标注。两项仍是 Corpus V1 冻结前置条件。
