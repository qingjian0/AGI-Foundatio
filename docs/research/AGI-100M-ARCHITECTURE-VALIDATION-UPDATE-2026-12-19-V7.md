# AGI-100M architecture validation update V7 — 2026-12-19

## Scope and provenance

This report records the latest completed rerun on PR #47. It is a separate measurement round from V6; do not average the rounds or overwrite V6 values.

- Repository: `qingjian0/AGI-Foundatio`
- PR: #47
- Full-context profile workflow: [run 50455246612](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455246612)
- AdamW workflow: [run 50455246617](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455246617)
- Foundation validation: [run 50455246614](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455246614), success
- 10M prototype validation: [run 50455246588](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455246588), success
- Runtime profile artifacts: Transformer memory ladder `17296063608`; diagonal SSM `17296775687`; RWKV `17296192601`; linear attention `17296926732`.
- AdamW artifacts: Transformer `17296183358`; diagonal SSM `17296343497`; RWKV `17296766458`; linear attention `17296607363`.

## Measurement environment

PyTorch 2.16.0+cpu; CPU; one thread; batch size 1; sequence length 2048; FP32. Each family is a separate run. The Transformer 2048 result is the final rung of its fresh-subprocess memory ladder.

## Latest full-context forward/backward profiles

| Family | Trainable parameters | Forward (s) | Backward (s) | Forward tokens/s | Backward tokens/s | Peak RSS after backward (bytes) |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 100,024,704 | 9.559355 | 14.357492 | 214.240 | 142.643 | 5,863,177,240 |
| Diagonal SSM | 99,999,240 | 15.462980 | 29.652761 | 132.445 | 69.066 | 3,845,550,080 |
| RWKV-inspired | 99,999,672 | 9.971659 | 19.294643 | 205.382 | 106.143 | 4,358,197,248 |
| Linear Attention | 99,971,370 | 68.715623 | 197.327750 | 29.804 | 10.379 | 3,001,094,144 |

All four jobs completed and reported finite gradients. The Transformer memory ladder passed at 256, 512, 1024, and 2048 tokens.

## Latest full-context AdamW single-step profiles

Optimizer: AdamW, learning rate 0.0003, betas (0.9, 0.95), weight decay 0.1, foreach=false, one optimizer step.

| Family | Forward (s) | Backward (s) | AdamW update (s) | Peak RSS after update (bytes) | Optimizer state finite | Parameter probe changed |
|---|---:|---:|---:|---:|---|---|
| Transformer | 11.711430 | 18.202796 | 0.289834 | 5,918,679,040 | yes | yes |
| Diagonal SSM | 17.944104 | 47.807564 | 0.451713 | 4,098,228,224 | yes | yes |
| RWKV-inspired | 8.670196 | 19.107519 | 0.159361 | 4,368,736,256 | yes | yes |
| Linear Attention | 45.170529 | 136.839666 | 0.754843 | 3,043,807,232 | yes | yes |

All four optimizer jobs completed successfully. Gradient tensors and optimizer states were finite; the parameter probe changed after the optimizer step.

## Transformer memory ladder

| Context | Forward (s) | Backward (s) | Forward tokens/s | Backward tokens/s | Peak RSS after backward (bytes) |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.542699 | 0.924796 | 471.717 | 276.818 | 1,421,697,024 |
| 512 | 1.178670 | 1.864210 | 434.388 | 274.647 | 1,603,706,880 |
| 1024 | 3.289932 | 4.824707 | 311.253 | 212.241 | 2,546,077,696 |
| 2048 | 9.559355 | 14.357492 | 214.240 | 142.643 | 5,863,177,240 |

## Interpretation

- This rerun differs materially from V6. Keep both rounds as independent observations; do not average them into a synthetic benchmark.
- In this latest CPU profile, Transformer has the highest measured forward/backward throughput among these four reference implementations; RWKV is close on forward throughput. This is a single-run CPU engineering profile, not a robust performance ranking.
- RWKV has the fastest AdamW update in this run; Linear Attention has the lowest peak RSS but the slowest forward/backward profile.
- The results do not establish GPU performance, convergence, sample efficiency, downstream quality, or general capability. No formal 100M pretraining run was performed.
- No final architecture winner is selected. Continue with repeated controlled seeds, matched data/tokenizer, optimizer-step-inclusive end-to-end throughput, and learning-curve evaluation before promotion.

## 10M prototype status

The 10M prototype validation workflow passed. Its artifact confirms the 10M instantiation/audit stage; this is implementation and parameter-accounting evidence, not a 100M training result.
