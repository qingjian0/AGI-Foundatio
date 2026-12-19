# AGI-100M architecture validation update — 2026-12-19 V5

## Executive status

This update records the completed GitHub Actions validation on PR #47 head
`28c8cdb6e4a2999549b74a1fe2ce00340778a255`.

All four 100M architecture families passed:
- full-context CPU forward/backward at sequence length 2048;
- finite-gradient checks;
- a separate one-step full-context AdamW update;
- the 10M architecture prototype validation and Foundation validation workflows.

These are engineering/runtime checks. They are not matched-budget pretraining, learning-curve evidence, or a model-quality ranking.

## 1. 100M full-context CPU profiles

Conditions reported by the artifacts:
- PyTorch `2.16.0+cpu`;
- CPU, one thread;
- batch size 1;
- sequence length 2048;
- all family runtime artifacts report finite gradients;
- no optimizer step in the forward/backward-only profile.

| Family | Candidate | Trainable parameters | Forward (s) | Backward (s) | Forward tokens/s | Backward tokens/s | Peak RSS after backward (bytes) |
|---|---|---:|---:|---:|---:|---:|---:|
| Transformer | A100-TRF-001 | 100,024,704 | 11.919745 | 18.373672 | 171.816 | 111.464 | 5,832,826,880 |
| Diagonal SSM | A100-SSM-001 | 99,999,240 | 14.852976 | 31.102175 | 137.885 | 65.847 | 3,793,764,352 |
| RWKV-inspired | A100-RWKV-001 | 99,999,672 | 10.865873 | 20.030729 | 188.480 | 102.243 | 4,646,305,792 |
| Linear Attention | A100-LIN-001 | 99,971,370 | 42.491482 | 122.173669 | 48.198 | 16.763 | 3,026,739,200 |

Transformer source is the 2048-token rung in the memory-ladder artifact; the other rows are their family runtime artifacts. RSS is the process peak reported after backward, not a portable estimate of accelerator memory.

### Transformer context ladder

The Transformer memory ladder completed all four tested rungs:
- 256 tokens: forward 0.692651 s, backward 1.242531 s, peak RSS 1,415,802,880 bytes;
- 512 tokens: forward 1.493728 s, backward 2.602748 s, peak RSS 1,586,302,976 bytes;
- 1024 tokens: forward 4.094174 s, backward 6.532613 s, peak RSS 2,528,043,008 bytes;
- 2048 tokens: forward 11.919745 s, backward 18.373672 s, peak RSS 5,832,826,880 bytes.

All four rungs passed in isolated subprocesses.

## 2. Full-context AdamW single-step profiles

Conditions reported by the artifacts:
- PyTorch `2.16.0+cpu`, CPU, one thread;
- batch size 1, sequence length 2048;
- AdamW learning rate 0.0003, betas (0.9, 0.95), weight decay 0.1, foreach=false;
- exactly one optimizer update per family;
- optimizer state finite and parameter probe changed in every family;
- formal training runs: zero.

| Family | Trainable parameters | Forward (s) | Backward (s) | AdamW update (s) | Peak RSS before/after update (bytes) |
|---|---:|---:|---:|---:|---:|
| Transformer | 100,024,704 | 11.668403 | 18.304350 | 0.295724 | 5,918,928,896 |
| Diagonal SSM | 99,999,240 | 15.365910 | 41.416438 | 0.338905 | 3,681,988,608 |
| RWKV-inspired | 99,999,672 | 7.324554 | 22.858779 | 0.349375 | 4,400,435,200 |
| Linear Attention | 99,971,370 | 51.730666 | 142.258200 | 0.635194 | 3,019,792,384 |

Memory peaks are separate process measurements from the forward/backward profile above. They should not be interpreted as an accelerator memory benchmark.

### Engineering interpretation

- RWKV-inspired has the highest reported CPU forward throughput in this batch.
- Linear Attention has the lowest process RSS but much lower throughput at the tested 2048-token context.
- Transformer has the shortest measured AdamW update step in this batch.
- Diagonal SSM is between the other families on the reported CPU throughput and memory measurements.

These observations are limited to this implementation, CPU, thread count, batch, context, and benchmark harness. They do not establish which family will learn best, generalize best, or run fastest on a GPU.

## 3. Distinct 10M architecture registries — do not conflate the two

### A. 25-family research registry

Artifact `17293488806`, produced by the successful PR #47 prototype workflow, reports:
- 1,000 registry candidates across 25 families, exactly 40 candidates per family;
- provenance split: 600 established, 200 original, 200 theoretical;
- 1,000 unique candidate IDs and factor signatures;
- 4 reference variants compiled/instantiated/runtime-validated as exemplars;
- 996 registry entries remain schema-generated only;
- candidate training runs: zero.

The factor audit explicitly reports no shared factor vectors between families. The registry is balanced by candidate count, but it is **not** a matched cross-family factorial design. Cross-family ranking from this registry would confound family identity with different factor combinations.

### B. 10-family instantiated candidate sweep

Artifacts `17293527724` and `17292749948`, produced by PR #30 Foundation validation, report a separate 10-family sweep:
- 1,000 static candidates, 100 per family;
- all 1,000 candidate models instantiated and released sequentially for unique trainable-tensor parameter counting;
- 1,000/1,000 passed, zero construction errors, zero failed candidates;
- zero formula/instantiated parameter mismatches;
- zero candidates outside the configured ±2% target window;
- peak RSS reported as 400.75 MiB;
- no training performed.

This is a successful instantiated-parameter audit, not a 1,000-model training experiment. Its ten-family catalogue is a separate candidate set from the 25-family research registry above.

## 4. Corpus-plan audit carried by the prototype validation artifact

The corpus-plan audit reports a 2,000,000,000-unit target where the unit is UTF-8 bytes equal to byte-tokenizer tokens. The planned mix is:
- Chinese 35%: 700M;
- English 20%: 400M;
- code 15%: 300M;
- math/logic 10%: 200M;
- science/technology 10%: 200M;
- general web 5%: 100M;
- books/encyclopedia 3%: 60M;
- other 2%: 40M.

The plan sums exactly to 2B units and reports no allocation errors. However, the same audit reports 18 registered sources, 14 used sources, **zero approved sources**, and 14 pending source approvals. Its state is `valid_plan_pending_human_approvals`; it is a valid allocation plan, not an approved or assembled training corpus.

## 5. Workflow and artifact provenance

PR #47 head at time of validation:
`28c8cdb6e4a2999549b74a1fe2ce00340778a255`

Successful workflow runs:
- Full-context profiles: [50448369983](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50448369983)
  - RWKV artifact: `17293943018`
  - Linear Attention artifact: `17293489275`
  - Transformer memory ladder artifact: `17294255710`
  - Diagonal SSM artifact: `17292804867`
- AdamW profiles: [50448368820](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50448368820)
  - Linear Attention artifact: `17294560018`
  - RWKV artifact: `17294246180`
  - Transformer artifact: `17294181041`
  - Diagonal SSM artifact: `17293937430`
- 10M architecture prototype validation: [50448368783](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50448368783)
  - artifact: `17293488806`
- Foundation validation: [50448368731](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50448368731)

## 6. Next promotion gates

1. Run matched-token-budget training with multiple seeds, identical tokenizer, data ordering/splits, optimizer schedule, context, and evaluation.
2. Add held-out language, code, math/reasoning, long-context, and compositional generalization evaluations.
3. Compare families on the same accelerator and controlled precision/batch/sequence settings.
4. Generate a family-aware matched factorial design before making cross-family claims from the 25-family registry.
5. Keep source permission approvals and human content-quality review separate; do not mark the 2B corpus ready until the approval ledger and actual byte-token inventory are complete.

**Current decision:** all four 100M families are engineering-runnable on the tested CPU setup; no family is selected as the learning winner; no formal 100M pretraining run is evidenced by these artifacts.
