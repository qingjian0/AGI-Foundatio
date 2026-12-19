# AGI-100M architecture validation update — 2026-12-19 (v3)

## Evidence identity

- PR: #47, branch `research/agi-10m-1000-architecture-v2`
- Verified HEAD before this report: `5de0b2f9957de5f92ee61c160dbef0449128f372`
- Full-context family profile: [run 50440347508](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50440347508), all four jobs successful.
- Architecture/prototype validation: [run 50440347530](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50440347530), complete and successful.
- The paired optimizer workflow on an earlier branch HEAD `15bb7e563e9ea805a2a34e1a10f4b969e3bc5f3a): [run 50438020480](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50438020480), all four jobs successful. The optimizer workflow triggered by the current HEAD, [run 50440347537](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50440347537), was still pending when this report was prepared. Do not treat the earlier optimizer artifacts as current-HEAD CI.

## Four-family 2,048-token CPU profile

Conditions: CPU, PyTorch 2.16.0+cpu, one thread, batch size 1, FP32, sequence length 2,048. The Transformer values come from the successful 2,048 rung of its four-rung memory ladder.

| Family | Parameters | Forward (s) | Backward (s) | Forward tok/s | Backward tok/s | Peak RSS after backward |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 100,024,704 | 13.895 | 20.755 | 147.39 | 98.68 | 5.832 GB |
| Diagonal SSM | 99,999,240 | 16.290 | 41.292 | 125.72 | 49.60 | 3.883 GB |
| RWKV-inspired | 99,999,672 | 11.346 | 23.344 | 180.50 | 87.73 | 4.445 GB |
| Linear Attention | 99,971,370 | 54.039 | 146.359 | 37.90 | 13.99 | 3.001 GB |

All four profile artifacts report finite gradients. In this particular run, RWKV has the shortest forward and backward wall times; Transformer uses the most memory; Linear Attention uses the least measured process RSS but is substantially slower. These are hosted CPU engineering measurements, not model-quality results or a stable hardware-independent ranking.

## Transformer context ladder and 100M execution gate

The Transformer memory ladder passed all four rungs: 256, 512, 1,024, and 2,048 tokens. Peak RSS after backward at the 2,048 rung was 5,832,355,840 bytes.

The completed architecture/prototype workflow also passed:
- all four selected family compiler/runtime smoke checks (Transformer, diagonal SSM, RWKV-inspired, Linear Attention);
- the four-family 100M parameter-budget audit, with all candidates within 1% of 100M;
- 100M Transformer, diagonal SSM, and RWKV forward/backward smoke tests;
- the real 100M CPU forward/backward smoke;
- one 64-token Linear Attention checkpoint chunk profile;
- matched-training matrix and trainer dry-runs;
- seven 10M candidate one-step training-path smokes and initial byte-LM calibration;
- corpus source registry and exact byte-mixture structural validation.

These checks validate executable paths and workflow contracts. The seven 10M one-step smokes use tiny synthetic CI fixtures and are not matched-budget learning runs.

## Optimizer evidence boundary

Run 50438020480 completed four full-context AdamW single-step jobs successfully on the earlier HEAD `15bb7e563e9ea805a2a34e1a10f4b969e3bc5f3a`. The artifacts verify finite gradients, finite optimizer state, and changed parameter probes for all four families. The current-HEAD optimizer workflow 50440347537 remains pending; revalidate it before calling optimizer coverage current.

Every optimizer artifact records one synthetic update and `formal_training_runs: 0`. A single AdamW step is an engineering smoke, not pretraining.

## 1,000-candidate registry: coverage and design correction

The current audit confirms:
- 1,000 registry entries across 25 families, 40 entries per family;
- 1,000 unique factor vectors across the full catalogue;
- zero factor vectors shared across families;
- the catalogue is balanced by family count but is **not** a matched cross-family factorial grid;
- four selected family-native candidate compilers/runtime implementations are validated;
- 996 catalogue variants remain schema-generated only;
- candidate training runs: 0.

Consequently, family-level comparisons across the 1,000-entry catalogue remain confounded by different factor combinations. The next catalogue iteration must introduce shared cross-family controls (parameter budget, context, data, token budget, optimizer, seeds, evaluation) while retaining family-native mechanism axes. Do not force architecture-specific mechanisms into a universal generic factor vector.

## Corpus-unit boundary

The architecture-side corpus plan artifact describes a 2,000,000,000 **UTF-8 byte / byte-tokenizer-token** target, with all 14 active source allocations still pending approval. It is not the separate 2B SentencePiece-token corpus target. Keep these accounting tracks separate; no corpus release or formal pretraining is established by this validation.

## Promotion gate

Keep all four 100M families in the candidate set. Promotion requires current-HEAD optimizer validation, an approved and frozen corpus/tokenizer contract, equal-token-budget learning curves, at least three seeds, held-out capability evaluation, checkpoint recovery, and comparable throughput on the same accelerator. No architecture winner is declared, and formal 100M training runs remain 0.
