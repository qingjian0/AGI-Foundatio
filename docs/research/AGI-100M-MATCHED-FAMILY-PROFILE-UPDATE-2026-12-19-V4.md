# AGI-100M latest matched-family profile and optimizer update — 2026-12-19 (v4)

## Evidence identity

- PR #47 branch: `research/agi-10m-1000-architecture-v2`
- Evidence HEAD: `adf2c0e13b2a3f10e458130ce3c2cb7bdf8e4b77`
- Full-context profile workflow: [run 50455821956](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455821956), all four jobs successful.
- Full-context AdamW workflow: [run 50455821957](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455821957), all four jobs successful.
- Architecture prototype workflow: [run 50455822022](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455822022), successful.
- Foundation validation: [run 50455821997](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455821997), successful.

## Latest 2,048-token CPU profile

Conditions: CPU, PyTorch 2.16.0+cpu, one thread, batch size 1, FP32, sequence length 2,048. All four profiles report finite gradients and passed status.

| Family | Parameters | Forward (s) | Backward (s) | Forward tok/s | Backward tok/s | Peak RSS after backward |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 100,024,704 | 13.895 | 20.755 | 147.39 | 98.68 | 5.832 GB |
| Diagonal SSM | 99,999,240 | 12.233 | 25.570 | 167.41 | 80.09 | 3.806 GB |
| RWKV-inspired | 99,999,672 | 14.288 | 30.112 | 143.34 | 68.01 | 4.362 GB |
| Linear Attention | 99,971,370 | 54.512 | 147.647 | 37.57 | 13.87 | 3.020 GB |

Transformer memory ladder passed 256, 512, 1,024 and 2,048 tokens. Peak RSS after backward at 2,048 was 5,832,335,360 bytes.

These are CPU engineering profiles. They are not training-quality measurements, and timing differences across separate CI runs should not be interpreted as a controlled benchmark delta.

## Latest full-context AdamW single-step results

Conditions: CPU, PyTorch 2.16.0+cpu, one thread, batch size 1, sequence length 2,048, AdamW, one synthetic optimizer update. All four artifacts report finite gradients, finite optimizer state, and a changed parameter probe.

| Family | Forward (s) | Backward (s) | Optimizer step (s) | Peak RSS before optimizer step |
|---|---:|---:|---:|---:|
| Transformer | 11.664 | 18.274 | 0.298 | 5.919 GB |
| Diagonal SSM | 11.729 | 24.280 | 0.191 | 3.906 GB |
| RWKV-inspired | 11.616 | 34.380 | 0.480 | 4.439 GB |
| Linear Attention | 66.207 | 190.637 | 0.910 | 3.020 GB |

The artifacts use AdamW learning rate 3e-4, betas (0.9, 0.95), weight decay 0.1, foreach=false, and exactly one update. This validates the optimizer execution path, not convergence or learning capability.

## Engineering interpretation

- Transformer is the fastest backward path in this run, but has the highest measured memory.
- Diagonal SSM has the lowest memory among the three faster families and a competitive full-context runtime.
- RWKV completes the optimizer step with finite state, but its backward time is higher than Transformer and SSM in this run.
- Linear Attention has the lowest memory footprint but remains much slower in forward/backward and optimizer-step execution.

Keep Transformer, SSM and RWKV as primary matched-training candidates; retain Linear Attention as a performance-optimization track. This is an engineering shortlist, not a model-quality winner ranking.

## Evidence boundary and next gate

- Four-family full-context profiles: 4/4 passed.
- Four-family full-context AdamW single-step smoke: 4/4 passed.
- Formal 100M pretraining runs: 0.
- No matched-token-budget learning curves or held-out capability comparison has been established.

Promotion requires a frozen shared corpus/tokenizer, equal training-token budget, same evaluation protocol, at least three seeds, checkpoint recovery, and comparable hardware. Do not count a single synthetic AdamW update as pretraining.
