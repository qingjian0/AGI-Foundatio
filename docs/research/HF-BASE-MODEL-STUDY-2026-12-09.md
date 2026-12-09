# Hugging Face backbone study and benchmark protocol

Date: 2026-12-09  
Branch: `research/hf-backbone-benchmark-v1`

## Purpose

This study selects external pretrained backbones as experimental controls for AGI-Foundatio. A backbone is not an AGI architecture: memory, world modelling, planning, causal learning, tool use, continual learning, and evaluation remain separate system-level capabilities.

## Verified candidate registry

Repository metadata, README cards, and file trees were inspected on 2026-12-09. Values below distinguish model-card claims from repository metadata.

| Candidate | Reported parameters | Architecture | Training/context facts from card | License/tag | Role |
|---|---:|---|---|---|---|
| [GPT-X3-150M](https://huggingface.co/AxiomicLabs/GPT-X3-150M) | 149,400,930 | TX5 hybrid: 18 GDN2 + 6 gated GQA layers | 75B compute tokens; 2,048 training block; LFM2.5 tokenizer | Apache-2.0 | Small hybrid language baseline |
| [Mamba-3 SISO 187M](https://huggingface.co/state-spaces/mamba3-siso-187m) | 187M (card) | 12-layer SISO SSM; no attention | 100B FineWeb-Edu tokens; context 2,048; BF16 | Apache-2.0 | Recurrent-state baseline |
| [Mamba-3 MIMO 187M](https://huggingface.co/state-spaces/mamba3-mimo-187m) | 187M (card) | 12-layer MIMO SSM; rank 4; no attention | 100B FineWeb-Edu tokens; context 2,048; BF16 | Apache-2.0 | Matched SISO/MIMO ablation |
| [RWKV-7 1.5B](https://huggingface.co/RWKV/RWKV7-1.5B-20260805) | 1,527,668,736 (Hub metadata) | Recurrent RWKV-7 | Card describes 16,384 training context; tokenizer.json included | Apache-2.0 | Long-state recurrent comparison |
| [Falcon-H1-0.5B-Base](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Base) | 521,411,104 (Hub metadata) | Hybrid Transformer + Mamba | Card provides benchmark table; standard Transformers loading | Falcon-LLM License | Hybrid architecture comparison |
| [OLMo-Hybrid-7B](https://huggingface.co/allenai/OLMo-Hybrid-7B) | 7B (card) | 75% gated DeltaNet + 25% attention | 5.50T training tokens; 65,536 context | Apache-2.0 | Large-scale architecture reference |
| [Pythia-160M](https://huggingface.co/EleutherAI/pythia-160m) | 212,654,688 (Hub safetensors metadata) | GPT-NeoX Transformer | Pile; 154 checkpoints; controlled training suite | Apache-2.0 | Training-dynamics control |

### Important interpretation notes

1. Pythia-160M is a suite name. The Hub safetensors metadata currently reports 212,654,688 total parameters. Do not treat the nominal suite label as an exact parameter count.
2. GPT-X3 leaderboard scores and training details are author-reported model-card claims; this project has not independently reproduced them.
3. Mamba-3 SISO/MIMO are the cleanest architectural comparison in this set: same reported size, layer count, hidden size, state size, training corpus/token count, and context, with the SISO/MIMO mixer as the main intended difference. Verify exact config and runtime parity before attributing observed differences solely to MIMO.
4. Mamba-3 cards specify the Llama-3.1-8B tokenizer. Tokenizer access may require separate authorization. Supply `--tokenizer` explicitly when needed.
5. Falcon-H1-0.5B uses Falcon-LLM License, not Apache-2.0.
6. Model-card context length, configured maximum position length, and context actually used during pretraining are separate fields. Record each independently.
7. A model card or benchmark score is not a capability result for AGI-Foundatio.

## Learning-dynamics extension: SmolLM2 intermediate checkpoints

A separate repository, [SmolLM2-135M Intermediate Checkpoints](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints), releases checkpoints every 240,000 optimizer steps, approximately 250B tokens per checkpoint. The repository's own loading example sets both model and tokenizer to the same checkpoint revision (for example `step-240000`).

This creates a useful longitudinal control unavailable from a final checkpoint alone:
- Compare selected checkpoints (e.g. `step-240000`, later published steps) on the same frozen task suite.
- Record checkpoint revision, training-step label, and corresponding token estimate.
- Track task accuracy, OOD gap, representation sensitivity, output entropy, and calibration over training.
- Do not infer a smooth learning curve from only one intermediate checkpoint; enumerate available revisions before designing the full sweep.

This is a **learning-dynamics research track**, not a parameter-matched new architecture. The registry alias `smollm2-135m-intermediate` points to the intermediate-checkpoint repository; pass an explicit revision such as `--revision step-240000`.

## Additional candidates added in round 2

The first registry omitted a high-value same-scale dense Transformer baseline and a multilingual scale reference. Add:

| Candidate | Reported parameters | Architecture / training | License | Role |
|---|---:|---|---|---|
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | 134,515,008 (Hub metadata) | Decoder-only Transformer; model card reports 2T pretraining tokens; English-focused | Apache-2.0 | **Primary same-scale challenger** to GPT-X3-150M and the 129.6K-parameter in-house model |
| [Qwen2.5-0.5B Base](https://huggingface.co/Qwen/Qwen2.5-0.5B) | 494,032,768 (Hub metadata) | 24 layers; 0.36B non-embedding parameters; 32,768-token context; multilingual (29+ languages) | Apache-2.0 | Multilingual / larger-scale reference, not parameter matched |

The SmolLM2 model card reports zero-shot base-model results: HellaSwag 42.1, ARC average 43.9, PIQA 68.4, MMLU cloze 31.5, CommonsenseQA 33.9, TriviaQA 4.1, Winogrande 51.3, OpenBookQA 34.6, and GSM8K 5-shot 1.4. These are author-reported scores from the model card, not results reproduced by this repository. Keep base and instruction-tuned scores separate.

Qwen2.5-0.5B is a pretrained base checkpoint, not the Instruct variant. Its model card reports 0.49B total parameters, 0.36B non-embedding parameters, 24 layers, and 32,768 context. It is a scale/multilingual reference and must not be presented as a fair 135–190M parameter comparison.

## Experimental groups

### Group A — controlled small-model comparison

- GPT-X3-150M
- Mamba-3 SISO-187M
- Mamba-3 MIMO-187M
- Pythia-160M (report actual Hub parameter count)

Compare exact parameter counts, tokenizer, prompt tokenization, model dtype, hardware, generated-token count, latency, throughput, peak accelerator memory, and task scores. Because the tokenizers differ, report both raw text task scores and tokenizer-specific token counts.

### Group B — recurrent-state comparison

- Mamba-3 SISO/MIMO
- RWKV-7 1.5B

This is not parameter matched. Treat it as a qualitative architectural comparison unless a matched-size RWKV checkpoint is added.

### Group C — hybrid architecture references

- Falcon-H1-0.5B
- OLMo-Hybrid-7B

Use as reference implementations, not as direct small-model controls. OLMo-Hybrid-7B is a separate scale tier.

## Required benchmark tasks

Each model is evaluated on the same fixed, versioned prompt set:

1. Next-token / short continuation sanity checks.
2. Delayed retrieval: retrieve a fact after distractor spans.
3. Interference: retain a target fact while similar distractors are introduced.
4. State tracking: update a changing variable over multiple events.
5. Causal intervention: predict outcomes under explicit interventions.
6. Counterfactual: compare factual and altered transition outcomes.
7. Planning: solve deterministic multi-step grid/state-transition tasks.
8. Held-out composition: combine rules not seen as a complete training example.
9. Continual learning: learn task B and measure retention on task A.
10. Calibration/selective prediction: score accuracy and coverage separately; include always-abstain and fixed-rule baselines.

For synthetic tasks, split by generated rule family and seed, not by randomly splitting near-duplicate examples. Report at least three seeds for any training comparison.

## Metrics

- Exact match / task success.
- Accuracy conditional on answering.
- Coverage and abstention rate.
- False attribution / invalid action rate.
- Delayed-retrieval accuracy as a function of distractor length.
- Old-task retention and new-task acquisition.
- Generalization gap on held-out rule families.
- Prefill latency, decode latency, generated tokens/s, peak VRAM.
- Model load time and dependency/version manifest.

Do not collapse these into one score until component metrics and weighting are preregistered.

## Execution protocol

The script `scripts/benchmark_hf_backbones.py` provides a common local smoke benchmark for models supported by Transformers and a dedicated Mamba-3 loader path.

Example:

```bash
python -m pip install torch transformers huggingface_hub
python scripts/benchmark_hf_backbones.py --model gpt-x3 --device auto --max-new-tokens 64 --output results/gpt-x3-smoke.json
python scripts/benchmark_hf_backbones.py --model falcon-h1 --device auto --max-new-tokens 64 --output results/falcon-h1-smoke.json
python scripts/benchmark_hf_backbones.py --model rwkv7 --device auto --max-new-tokens 64 --output results/rwkv7-smoke.json
```

Mamba-3 requires a CUDA-enabled PyTorch build and the official Mamba package. The model card's documented installation is:

```bash
pip install git+https://github.com/state-spaces/mamba.git --no-build-isolation
```

Then run, supplying an accessible tokenizer:

```bash
python scripts/benchmark_hf_backbones.py --model mamba3-siso --tokenizer meta-llama/Llama-3.1-8B --device cuda --output results/mamba3-siso-smoke.json
python scripts/benchmark_hf_backbones.py --model mamba3-mimo --tokenizer meta-llama/Llama-3.1-8B --device cuda --output results/mamba3-mimo-smoke.json
```

A successful smoke run proves only that the selected checkpoint can load and generate in that environment. It does not prove reasoning, memory, transfer, or AGI capability.

## Promotion gates

A backbone can be promoted from candidate to preferred experimental baseline only when:

1. The exact checkpoint revision and license are recorded.
2. Model loading and deterministic inference succeed on named hardware.
3. At least three seeds are evaluated for trained task comparisons.
4. It is compared with parameter/compute-aware baselines.
5. It improves at least one preregistered cognitive metric without unacceptable regression in other core metrics.
6. The result is reproducible from a checked-in command and environment manifest.

## Current decision

Use GPT-X3-150M, Mamba-3 SISO/MIMO, and Pythia as the first small-model experimental set. Add RWKV-7 as a recurrent-state scale reference. Keep Falcon-H1 and OLMo-Hybrid in the hybrid-architecture reference set. No single backbone is selected as the AGI-Foundatio core until the benchmark evidence exists.
