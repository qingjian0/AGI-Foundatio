# AGI-100M architecture validation update — 2026-12-19 V6

## Executive status

PR #47 head at the start of this validation cycle was
`facc06dbdec0c093b9207823b364e2e11cbc4068`.

The follow-up GitHub Actions cycle completed successfully:
- full-context CPU profiles: run `50450217351`;
- full-context AdamW one-step profiles: run `50450217348`;
- 10M architecture prototype validation: run `50450217374`;
- Foundation validation: run `50450217329`.

All four 100M families passed the 2048-token CPU forward/backward and finite-gradient checks, and all four completed one AdamW update with finite optimizer state and a changed parameter probe. The 10M prototype and foundation workflows also passed.

## 1. Latest full-context CPU profiles

Conditions: PyTorch `2.16.0+cpu`, CPU, one thread, batch size 1, sequence length 2048. Transformer is measured at the 2048 rung of its four-rung memory ladder. The other three use their full-context runtime artifacts.

| Family | Parameters | Forward (s) | Backward (s) | Forward tokens/s | Backward tokens/s | Peak RSS after backward |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 100,024,704 | 14.782666 | 23.037695 | 138.541 | 88.898 | 5,832,736,768 B |
| Diagonal SSM | 99,999,240 | 11.981839 | 22.556439 | **170.925** | **90.794** | 3,975,892,992 B |
| RWKV-inspired | 99,999,672 | 14.282046 | 29.231378 | 143.397 | 70.062 | 4,555,382,784 B |
| Linear Attention | 99,971,370 | 58.582463 | 165.633046 | 34.959 | 12.365 | **3,000,995,840 B** |

All four artifacts report finite gradients and zero formal training runs. These values supersede the prior V5 profile table for this later run cycle; do not average the two cycles together.

### Transformer memory ladder

All four rungs passed in isolated subprocesses:

| Context | Forward tokens/s | Backward tokens/s | Peak RSS after backward |
|---:|---:|---:|---:|
| 256 | 292.334 | 161.681 | 1,409,204,224 B |
| 512 | 271.597 | 155.128 | 1,611,710,464 B |
| 1024 | 196.224 | 123.564 | 2,527,789,056 B |
| 2048 | 138.541 | 88.898 | 5,832,736,768 B |

## 2. Latest full-context AdamW one-step profiles

Conditions: PyTorch `2.16.0+cpu`, CPU, one thread, batch size 1, context 2048; AdamW learning rate 0.0003, betas (0.9, 0.95), weight decay 0.1, foreach=false, exactly one update.

| Family | Parameters | Forward (s) | Backward (s) | AdamW update (s) | Peak RSS before/after update |
|---|---:|---:|---:|---:|---:|
| Transformer | 100,024,704 | 8.082133 | 12.201864 | 0.451327 | 5,927,686,144 B |
| Diagonal SSM | 99,999,240 | 15.446224 | 41.264522 | 0.335648 | 4,083,154,944 B |
| RWKV-inspired | 99,999,672 | 10.843656 | 24.632865 | **0.194313** | 4,350,590,976 B |
| Linear Attention | 99,971,370 | 45.437518 | 137.429302 | 0.759079 | **3,044,790,272 B** |

All four artifacts report finite gradients, finite optimizer state, and a changed parameter probe. The optimizer update timing is a single CPU step, not a sustained training throughput measurement.

## 3. Engineering interpretation

- In this latest forward/backward profile cycle, Diagonal SSM has the highest measured forward and backward token throughput.
- Linear Attention has the lowest peak process RSS but is much slower at 2048 context in this implementation.
- In the separate AdamW one-step cycle, RWKV-inspired has the shortest measured optimizer update.
- Transformer completes all four memory-ladder contexts, with process RSS increasing to about 5.83 GB at 2048.

The two benchmark workflows are separate processes and have visibly different forward/backward timings for some families. This is why each run cycle is reported separately rather than averaging measurements. CPU scheduling, process conditions, and benchmark variability must be controlled before making fine-grained performance claims.

No learning winner is selected. These measurements do not establish GPU performance, sample efficiency, convergence, generalization, or model quality.

## 4. Artifact provenance

Full-context profile run: [50450217351](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50450217351)
- Transformer memory ladder: `17294164509`
- Diagonal SSM: `17295261375`
- RWKV-inspired: `17294892695`
- Linear Attention: `17294912026`

AdamW profile run: [50450217348](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50450217348)
- Transformer: `17294860933`
- Diagonal SSM: `17294961131`
- RWKV-inspired: `17295206668`
- Linear Attention: `17295425704`

10M architecture prototype run: [50450217374](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50450217374), artifact `17294766815`.

Foundation validation run: [50450217329](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50450217329).

## 5. Next promotion gates

1. Run matched-token-budget pretraining with multiple seeds and identical tokenizer, data splits/order, optimizer schedule, context, and evaluation.
2. Add held-out Chinese/English language, code, math/reasoning, long-context, and compositional generalization evaluations.
3. Benchmark on the same accelerator with fixed precision, batch, sequence length, and kernel settings.
4. Report sustained tokens/s, examples/s, training loss curves, validation loss, and checkpoint recovery.
5. Keep architecture selection open until quality and efficiency are compared under matched training conditions.

**Current decision:** all four 100M families are engineering-runnable on the tested CPU setup; the latest measured CPU throughput ordering differs from the previous cycle; no family is selected as the learning winner; no formal 100M pretraining run is evidenced.
