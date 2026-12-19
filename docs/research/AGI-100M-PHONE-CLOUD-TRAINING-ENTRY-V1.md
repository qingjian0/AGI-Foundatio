# 手机云端 AGI-100M 训练入口说明

## 目的

`notebooks/agi100m_phone_cloud_training.ipynb` 将 PR #52 的可恢复 UTF-8 Byte 训练器接入 Kaggle GPU。它是 linear-attention 家族的 10M byte-token 短程 pilot，不是最终架构决策，也不构成智能能力结果。

## 当前状态

- 训练器：`scripts/train_agi_100m_linear_attention.py`，PR #52。
- Notebook 当前固定到 PR #59 的证据审核提交 `f89ea08d8e10b06b5655c95e6eafb4e386a96347`。该提交仍是 0/14 待审核状态，Notebook 会在强校验处停止。正式训练前，必须改为同时包含完整来源审批、相同 release manifest 指纹校验和训练器代码的 PR #59 release commit。
- 发布校验要求精确 2,000,000,000 字节、14 个活动来源、registry/mixture/approval 记录匹配、机器审核包完整及逐源证据哈希一致；release manifest 固定审核包指纹，训练器再次核对。
- 当前数据审核状态为 0/14 来源批准，没有正式语料 release；Notebook 会在强校验处停止。
- Notebook 训练完成后会另行 clone 固定的 PR #55 evaluator commit `56459e9cac687c43647ed3ee67a28b6e1ff99c3b`，对同一 checkpoint 生成合成认知与上下文报告；评测长度为 256/512/1024/2048/4096/8192 bytes，4096 与 8192 是相对 2048-byte 训练窗口的长度外推诊断。
- Kaggle 实机 GPU 执行、实际 checkpoint 严格加载和跨会话恢复尚未验证。

## Kaggle 使用

在 Kaggle 新建 Notebook，在 Settings 中启用 Internet 和 GPU 加速器，挂载正式 Dataset，提供以下路径：

```text
/kaggle/input/agi-approved-byte-corpus/
  corpus.bin
  release-manifest.json
```

顺序运行 Notebook 单元格。默认预算 10,000,384 byte-tokens，batch=1、sequence=2,048、gradient accumulation=1，共 4,883 个 optimizer steps。首次训练保持 `RESUME_CHECKPOINT=None`。训练结束后 Notebook 会调用 PR #55 评测器，对刚产生的 checkpoint 生成 `native-capability-report.json`。评测长度包含 256、512、1,024、2,048、4,096、8,192 bytes；后两档记为相对 2,048-byte 训练窗口的长度外推诊断。该评测集为合成任务，只作为诊断结果。GPU 总显存和空闲显存会在训练前打印，作为运行环境记录；它不替代完整训练峰值测量。结束后保存带 Output 的 Notebook Version。恢复时将已持久化 checkpoint 挂载为输入 Dataset 并填写路径，保持语料 hash、模型 manifest、seed、预算及其他训练参数完全相同。

不得用 `--dry-run` 或合成输入冒充真实语料训练；Notebook 不绕过发布门。

## 已知限制

1. 只接入 linear-attention 100M 候选；公平跨架构训练未完成。
2. 10M pilot 用于训练闭环、吞吐和 bits/byte 基线，不证明理解、推理或 AGI。
3. 训练序列长度为 2,048 bytes。线性递归模型代码可处理更长序列，Notebook 会跑至 8,192-byte 合成外推诊断；这只是评测入口，实际运行和有效利用率结果仍未知。
4. Kaggle `/kaggle/working` 在会话中断后不会自动变成持久 checkpoint；需先保存 Notebook Version / Output，再跨会话挂载恢复。
5. PR #52 的 CPU 回归成功不等于真实云 GPU 训练已经跑通；PR #55 的 evaluator 源码支持 trainer 的 `model_state_dict` 格式，参数量和架构 manifest 对齐，但 Notebook 中的跨分支 checkpoint 实际加载尚未执行。


## 静态核验记录（2026-12-20）

- Notebook JSON 可解析，符合 nbformat 4；7 个 Python 代码单元均通过 `ast.parse` 语法检查。
- 本次只做结构与语法核验，没有在 Kaggle 执行单元、下载语料、实例化 GPU 或加载实际 checkpoint。
- 当前 PR #56 head `ddb444a82b9ad3391713111bb9ef04f51c6aa509` 未发现 GitHub Actions workflow run。


- 本次修复了旧训练器 pin：原 `d53295bc0e4a61ed9b3f8adea59a9c894e4a8385` 未包含本轮来源证据记录；当前 review 版改 pin 到 `f89ea08d8e10b06b5655c95e6eafb4e386a96347`。审批完成后还要按最终 release commit 更新，不能沿用 review pin 开始正式训练。
