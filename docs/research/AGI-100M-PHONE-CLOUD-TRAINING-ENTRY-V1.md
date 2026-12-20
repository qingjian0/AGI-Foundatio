# 手机云端 AGI-100M 统一 ANC-Ω 训练入口说明

## 目的与固定实现

`notebooks/agi100m_phone_cloud_training.ipynb` 以 #60 集成提交 `b6a523411b03e46f12babf8ba8af4380135d12ae` 为固定训练代码，包含 #59 正式来源证据门、#52 可恢复训练器及 ANC-Ω 工厂。

默认 `MODEL_FAMILY="anc_omega"`，使用 `experiments/architecture-search/agi-100m-anc-omega-reference-v1.json`，模型公式参数量为 99,807,776，精确状态更新目前采用串行 Torch 后端。显式选择 `"linear_attention"` 可使用原候选作为对照。云端训练器路径保持 `scripts/train_agi_100m_linear_attention.py`，通过 manifest 决定家族。

## 当前明确阻塞

1. 当前固定提交中 14 个活动来源全部待审核（0/14），无正式 2,000,000,000 字节语料及 release manifest。因此不能启动正式训练。
2. 正式 release 完成后必须把 `REPOSITORY_COMMIT` 改为同时包含 ANC 工厂、严格审核证据、完整审批及对应 release 的准确 commit；不能使用旧 review-state pin 伪装批准。
3. 验证器核对 14 个活动来源及审核 packet 两种指纹、source pins、逐源证据字段、精确字节配额和语料 SHA-256；生产训练器在优化前再次调用同一校验。
4. #55 evaluator 固定 `56459e9cac687c43647ed3ee67a28b6e1ff99c3b` 只支持旧模型家族，不能构建或严格载入 ANC-Ω。因此默认 ANC-Ω 训练完成时只产生 `capability-evaluation-status.json` 的 `blocked_unsupported_model_family` 状态，不产生伪造的能力分数。后续需接入支持 ANC 模型工厂及严格 checkpoint 架构合同的评测器。

## Kaggle 使用

在 Kaggle Notebook Settings 中启用 Internet 与 GPU；挂载正式 Dataset：

```text
/kaggle/input/agi-approved-byte-corpus/
  corpus.bin
  release-manifest.json
```

首次运行保持 `RESUME_CHECKPOINT=None`，顺序执行 Notebook。默认预算 10,000,384 byte-tokens，batch=1、sequence=2,048、gradient accumulation=1，共 4,883 optimizer steps，激活检查点 chunk=64、checkpoint interval=500。默认 FP16 尚未实机验证；选择 BF16 时需 GPU 支持。模型家族与固定 commit 共同决定独立输出目录，避免不同架构 checkpoint 混用。

正式 release 强校验通过后才调用 CUDA 和训练子进程。训练统计含 tokens processed、吞吐、CUDA peak allocated memory、validation/test bits/byte，且按当前 seed、家族、语料 hash 和预算再次核对。

跨会话恢复需将已保存 checkpoint 挂载为 Kaggle Dataset 并指定路径；保持语料 hash、模型 manifest、seed、预算与训练合同完全一致。`/kaggle/working` 不保证跨会话持久化。

## 源码隔离与可复现

- 固定 commit 单独 checkout 到 commit 专属目录；核对实际 HEAD、工作树干净及导入的 `agi_ai.__file__` 所在路径。
- 训练和严格 release 校验通过独立 subprocess 的 `PYTHONPATH` 指向该 commit 的 `src` 与仓库根目录；不在 Notebook 全局进行 editable install。
- 若显式选择 Linear Attention，则另行 checkout 固定 #55 evaluator，通过另一个独立 subprocess 的 `PYTHONPATH` 和导入路径探针执行。两个 checkout 不覆盖同一个安装包。该旧评测器执行合成任务及 256/512/1024/2048/4096/8192 byte 上下文诊断；后两档是外推诊断，不代表有效长上下文推理。

## 验收状态与限制

- 2026-12-20 静态核验：Notebook JSON/nbformat 4.5 对应结构、唯一 cell ID、7 个 Python 代码单元通过 compile。没有执行 Notebook、下载语料、启用 Kaggle/云 GPU 或加载真实 checkpoint。
- #60 集成 CPU 回归不构成正式语料训练或 GPU 验证；正式来源审批必须真实完成。
- 10M pilot 只能验证语言模型训练闭环、吞吐、显存与 held-out bits/byte。同尺寸公平基线竞争、有效长上下文、GPU 并行内核与 AGI 能力均未验证。
- 不得以 `--dry-run`、合成输入或旧 #55 evaluator 的结果替代真实 ANC 训练及能力评估。
