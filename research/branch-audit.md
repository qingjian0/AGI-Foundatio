# 主线外研究成果审计 · 2026-12-26

[只读比对记录](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51938472542) · [基准提交](https://github.com/qingjian0/AGI-Foundatio/tree/4240a3178a8be4608097067542deb1ba137a0bc2)

以固定的 115 个 PR 索引为基准，排除已进入主线历史的分支和索引内的同提交分支。余下 38 个，其中 Genesis 同时对应新 [PR #123](https://github.com/qingjian0/AGI-Foundatio/pull/123)。当前无匹配 PR 头的为 37 个。分支会变化，本表不追溯断言两次盘点成员相同。

对各分支从共同祖先到分支头的变化，按 Git 模式、类型和对象号在主线所有路径（含快照）查重。共 443 种未匹配对象，31 个分支涉及 357 个主线缺失路径。内容变化也可能只是格式调整或旧版。无新路径不代表没有逻辑变化。没有自动回放删除、替换同名实现或启动旧工作流。

## 主线接入进度

上面的数字保留为盘点时的快照。已从 a266b0c 和 e2c2789 提取 Genesis 与 ANC Mixer，后者放在 src/agi_ai/anc_mixer.py。两者接入同一个优化器、混合权重和存档入口。未合并整个来源分支，未删除分支。

[首次对照日志](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51948201181)。种子 17、29、43，各用 3 个训练布局和 4 个迁移布局。每组每种模式均验证成功 12/12。下表统计迁移总步数，越少越好。

|配置|直接决策|带回放|带回放分种子步数|
|---|---:|---:|---|
|默认七核|92|93|27 / 37 / 29|
|加 Mixer|90|90|26 / 36 / 28|
|加 Genesis|96|96|38 / 29 / 29|
|同时加入|90|90|26 / 36 / 28|

默认保留七核。Genesis 按动作读取已验证历史，屏蔽与当前坐标相同的反馈。Mixer 使用逐步扫描。这组实验没有验证分块扫描等价性。模型初始化会影响随机数消耗和采集轨迹，且各组共享探索策略，无法据此认定某个模块具备独立推理能力。后续应固定采集数据并扩大布局范围。

在安装 CPU PyTorch 和 NumPy 后，从仓库根目录复现九核实验，输出目录须不存在。

```bash
python scripts/research_routes.py --joint --record nine.json --args --seed 17 --packed --cores omega scalable stable ridge a b c mixer genesis --out nine
```

## 2026-12-27 · 其余三个源码模块

- [分块训练](../src/agi_ai/anc_tbptt.py) 来源 ae68760。启用时先对 ScalableANC 做一次原始字节的下一字节预测，再用同一优化器进入联合训练。文档整体读入内存，分块限制反向传播长度。每个文档重置状态，块间保留状态并截断梯度。续训时不能重新指定预训练文档。
- [代数约束](../src/agi_ai/algebra_constraints.py) 来源 a00e80e。支持有限运算表推导、证书复核和可微损失。独立调用，不计入网格任务的模型成绩。
- [可逆转义](../src/agi_ai/reversible_codec.py) 来源 880726f。仅用于文本转义与还原，未更改默认字节格式。测试覆盖特殊符号和无效转义，尚未验证完整 SentencePiece 流程。

在仓库根目录使用 README 作为示例文档，指定未使用的输出路径。

```bash
python scripts/research_routes.py --joint --record stream.json --args --cores scalable --pretrain-document README.md --chunk-length 64 --out stream
```

原盘点的五个源码模块已有主线实现。历史训练脚本、工作流、数据与分支提交记录仍需单独核对。

## 优先审查

|源码|研究用途|接入前需要核实|
|---|---|---|
|anc_tbptt.py|ScalableANC 按文档分块学习，显式分离梯度|文档边界、状态重置、分块续训一致性|
|lm100m/anc_mixer.py|逐通道衰减与差量写入|短序列参考、反传、内存与速度|
|algebra_constraints.py|有限代数推导与证书复核|区分外部验证器和模型独立推导|
|reversible_codec.py|SentencePiece 特殊字符转义|字节往返、训练和评估编码版本|
|genesis.py|预测后反馈、循环证据状态与局部记忆|独立审阅 #123，排除当前标签提前进入预测|

新增路径包括 162 个脚本、90 个工作流、48 个文档、19 个实验文件、19 个测试、11 个报告、5 个源码文件、2 个笔记本和 1 个语料文件。表中“祖先”表示分支头已在某个 PR 头历史内，不保证后续版本保留该实现。

## 分支清单

|固定版本|差异路径|未匹配内容路径|其中新路径|PR 关系|
|---|---:|---:|---:|---|
|[feat/anc-omega-unified-mixer](https://github.com/qingjian0/AGI-Foundatio/tree/e2c278963b1095686940f8974ed061c5d119b0ea)|295|24|18|未匹配|
|[fix/agi-p0-audit-resume-20261219](https://github.com/qingjian0/AGI-Foundatio/tree/88f7cf2f590d15b8cc6850dbda95e24a9186e401)|336|65|59|未匹配|
|[fix/agi100m-source-url-policy-20261223](https://github.com/qingjian0/AGI-Foundatio/tree/aaa9ca17d4be43d12e26e389cf76213565354996)|87|26|1|未匹配|
|[integration/anc-omega-byte-eval-v1](https://github.com/qingjian0/AGI-Foundatio/tree/1919478ea1e26ab224b6196ca721df6f437df3a1)|44|42|41|未匹配|
|[integration/anc-omega-unified-v2](https://github.com/qingjian0/AGI-Foundatio/tree/754ad2a609df590ae0d3944232c9224672b3fcc0)|50|11|0|祖先|
|[integration/anc-unified-20261222](https://github.com/qingjian0/AGI-Foundatio/tree/1aba7514f55f3e9541b777941a49ebea9d6ba8b9)|88|19|0|祖先|
|[research/agi-10m-1000-architecture-v1](https://github.com/qingjian0/AGI-Foundatio/tree/fc08ee669283c19e6b0ede7768ddc8dbb10f7d90)|158|19|4|未匹配|
|[research/anc-adaptive-ridge-gate-20261223](https://github.com/qingjian0/AGI-Foundatio/tree/473659f5c3fc6cf4b8b4e929250b7765bc285c5f)|69|16|0|未匹配|
|[research/anc-dmo-objective-v1](https://github.com/qingjian0/AGI-Foundatio/tree/1d8bf96c5c1990c1322c5b58dc56e246b2a98095)|1|1|1|未匹配|
|[research/anc-geometry-edit-v1](https://github.com/qingjian0/AGI-Foundatio/tree/ed0db25f7fe5e7fb0ac92dc1dfc4c5c0af1e7b79)|14|10|6|未匹配|
|[research/anc-mobius-probe-v1](https://github.com/qingjian0/AGI-Foundatio/tree/88f351c58de1f052287b65fa5342ea1c7d7df7c5)|1|1|1|未匹配|
|[research/anc-packed-ivf-adaptive-v1](https://github.com/qingjian0/AGI-Foundatio/tree/b68336dd885fad35c27dff6fbafc5878943071e3)|5|5|5|未匹配|
|[research/anc-packed-ivf-nprobe-v1](https://github.com/qingjian0/AGI-Foundatio/tree/38aca835b378fadc5e77b8cb8681753e3a5ee716)|9|9|9|未匹配|
|[research/anc-packed-ivf-v1](https://github.com/qingjian0/AGI-Foundatio/tree/1b68e3b60fcb1da4ba6741d2fdf01070a2cc26bb)|2|2|2|未匹配|
|[research/anc-projective-autograd-probe](https://github.com/qingjian0/AGI-Foundatio/tree/c5eede76614709219ad356a815f95dcb7cdc782b)|1|1|1|未匹配|
|[research/anc-projective-scan-reference-v1](https://github.com/qingjian0/AGI-Foundatio/tree/8924e3ce9be444e5f57d2760819345a0f365d882)|1|1|1|未匹配|
|[research/anc-recall-audit-51357982473](https://github.com/qingjian0/AGI-Foundatio/tree/2dc8d6df52276dcca4f484825df5e3a2bbf31d03)|149|76|56|未匹配|
|[research/anc-reference-order-cpu-20261224](https://github.com/qingjian0/AGI-Foundatio/tree/026fa23a8d203fa1e78c631e8d085a40c6db947d)|56|54|51|未匹配|
|[research/anc-rls-capacity-control-20261223](https://github.com/qingjian0/AGI-Foundatio/tree/3c7d4ec52773493fc80f7ff74e69061bfcc0e988)|60|16|0|祖先|
|[research/anc-stage-acceptance-20261222](https://github.com/qingjian0/AGI-Foundatio/tree/066f0abce17519e6bfc99ed9cf83877209e43849)|14|5|1|未匹配|
|[research/anc-stage-evidence-v1](https://github.com/qingjian0/AGI-Foundatio/tree/647e32540a505472b0548f78f4040505cf9911cc)|12|8|4|未匹配|
|[research/anc-streaming-tbptt-contract-v1](https://github.com/qingjian0/AGI-Foundatio/tree/ae68760ff4e007b3b300d930b690fa32f46b2049)|71|28|11|未匹配|
|[research/anc-torch-adjoint-contract-v1](https://github.com/qingjian0/AGI-Foundatio/tree/e4da7c7172d849f6ab4cacf4f4fe8a019a96cdb5)|12|6|0|未匹配|
|[research/anc-training-evidence-gate-v1](https://github.com/qingjian0/AGI-Foundatio/tree/2c8dadd95a671cde45372af6416a21e2af190eaf)|1|1|1|未匹配|
|[research/cognitive-benchmark-v0](https://github.com/qingjian0/AGI-Foundatio/tree/37dc9524e12fe1a33829213b52197f44ca4a3333)|11|2|0|未匹配|
|[research/corpus-config-coverage-20261224](https://github.com/qingjian0/AGI-Foundatio/tree/0a479207f2c8d64b536522d31529c4d751435f24)|101|34|10|未匹配|
|[research/corpus-token-budget-planner-v1](https://github.com/qingjian0/AGI-Foundatio/tree/4b3dae2ca9e47db4c6ca5a1e45a2b37a6da6a4e5)|181|12|7|祖先|
|[research/genesis-native-cognition](https://github.com/qingjian0/AGI-Foundatio/tree/a266b0c22057218e07bea124ccf8dcf7061ad16b)|4|4|4|#123|
|[research/jot-omega-ssr-pilot](https://github.com/qingjian0/AGI-Foundatio/tree/ab6d27a7ea8ab81b8e3acdf138cee63ff2d243a8)|2|2|2|未匹配|
|[research/native-algebra-proof-study-20261224](https://github.com/qingjian0/AGI-Foundatio/tree/a00e80eaed49df2ffcf40cb0390c98db7a30c402)|143|74|55|未匹配|
|[research/native-memory-alignment-20261224](https://github.com/qingjian0/AGI-Foundatio/tree/9999ac49da38e8e07940d2a52b1f7c551c89af5b)|113|44|25|未匹配|
|[research/native-memory-heldout-language-v1](https://github.com/qingjian0/AGI-Foundatio/tree/98e236ad9f238c1b10251cb0422943ab4b2d682b)|6|6|6|未匹配|
|[research/native-packed-100k-cpu-smoke-v1](https://github.com/qingjian0/AGI-Foundatio/tree/4a88aa40ca06fcc8eb83940bf9ab4e593190f22f)|20|20|20|未匹配|
|[research/native-script-bytebpe-v1](https://github.com/qingjian0/AGI-Foundatio/tree/880726f3c9fae3d16322e1bfac71cc8b175ca423)|301|29|24|未匹配|
|[research/uagi-003-sensor-calibration](https://github.com/qingjian0/AGI-Foundatio/tree/6fb9944c89e8b1c90c40b8ba8dc245c89df1f84b)|5|0|0|祖先|
|[research/uagi-020-objective-redesign](https://github.com/qingjian0/AGI-Foundatio/tree/3fd52edd6f5aa9a74549d576d98ceba63457b140)|62|3|2|未匹配|
|[research/uagi-022-scaled-recurrent-prototype](https://github.com/qingjian0/AGI-Foundatio/tree/ecbaf84a762c9ab6a3a6c96f7f76e029f7aa2093)|65|3|2|未匹配|
|[research/work-efficient-scan-validation](https://github.com/qingjian0/AGI-Foundatio/tree/b3a5ab536ac144b2bbe4dae48303009ceec60fb7)|13|13|13|未匹配|

## 按分支追踪未匹配内容

同一文件可能出现在多条分支。标记“同路径”的行需与主线逐段比较。链接锁定到审计时的提交。


- [feat/anc-omega-unified-mixer 等分支](branches/group-1.md)
- [research/anc-dmo-objective-v1 等分支](branches/group-2.md)
- [research/anc-recall-audit-51357982473 等分支](branches/group-3.md)
- [research/cognitive-benchmark-v0 等分支](branches/group-4.md)
- [research/native-packed-100k-cpu-smoke-v1 等分支](branches/group-5.md)
