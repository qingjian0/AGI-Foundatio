# Hugging Face small-base candidate discovery queue — 2026-12-10

Status: **discovery queue only; not an approved ranking cohort**  
Source snapshot: Hugging Face Hub model search, text-generation, Transformers, English-tagged, ungated, Hub parameter metadata 90M–200M. Revisions below are immutable Hub commit SHAs observed during discovery.

## Why this file exists

The current frozen UAGI-025 cohort contains three tested lineages. Issue #28 requires at least 20 independently verifiable lineages before any broad percentile claim. Hub search returns many derivatives, quantizations, instruct checkpoints, and same-family checkpoints; raw search-result count is not lineage count.

This queue is a triage inventory. Do not add every row to a benchmark matrix. First verify the model card, license text, training provenance, base/instruct status, architecture loader, and loaded unique parameter count.

## Candidate inventory

| Candidate | Hub parameter metadata | Immutable revision | Hub license tag | Initial track / review note |
|---|---:|---|---|---|
| [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) | 137,022,720 | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | MIT | Tested frozen cohort; GPT-2 family |
| [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | 134,515,008 | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | Apache-2.0 | Tested frozen cohort; SmolLM family |
| [amd/AMD-Llama-135m](https://huggingface.co/amd/AMD-Llama-135m) | 134,105,856 | `9a224a07b9b0210299d8c19b9e694ac56ed3ba1d` | Apache-2.0 | Tested frozen cohort; verify code-tune lineage notes |
| [AxiomicLabs/GPT-X3-150M](https://huggingface.co/AxiomicLabs/GPT-X3-150M) | 149,400,930 | `13307c688426ad6ab297cd3f616715d6363f003d` | Apache-2.0 | General base candidate; custom GPT-X3 architecture |
| [openai-community/openai-gpt](https://huggingface.co/openai-community/openai-gpt) | 119,680,512 | `1e0d4f3028acbffb47fe933cea64619c5ec1a002` | MIT | Legacy GPT family; verify training provenance |
| [EleutherAI/gpt-neo-125m](https://huggingface.co/EleutherAI/gpt-neo-125m) | 150,364,416 | `21def0189f5705e2521767faed922f1f15e7d7db` | MIT | GPT-Neo lineage; verify exact card and loaded count |
| [JackFram/llama-160m](https://huggingface.co/JackFram/llama-160m) | 162,417,792 | `aca9b687d1425f863dcf5de9a4c96e3fe36266dd` | Apache-2.0 | Llama-style base candidate; verify provenance |
| [tarpous/zero-125m](https://huggingface.co/tarpous/zero-125m) | 124,680,960 | `69f7b1e683fc0836d8a8499d0a953c4198b39304` | Apache-2.0 | OLMo2-compatible from-scratch candidate |
| [exnivo/tinybrain-100m-base](https://huggingface.co/exnivo/tinybrain-100m-base) | 103,385,856 | `4143473a61a9870c3f929f73c5bf78738c393552` | Apache-2.0 | Llama-style from-scratch base; English |
| [nkthebass/tinybrainbot-100m-v6-base](https://huggingface.co/nkthebass/tinybrainbot-100m-v6-base) | 100,092,672 | `d156666135b41ede870cdbb2006b62ef6f5dd242` | Apache-2.0 | TinyBrainBot family; use v6 only, deduplicate older versions |
| [SupraLabs/Supra2-100M-Base](https://huggingface.co/SupraLabs/Supra2-100M-Base) | 100,684,032 | `8a3b26d1ac58201bd016f571864aa95a28d02002` | Apache-2.0 | Qwen3-style base; verify training and custom loader |
| [HuggingFaceTB/nanowhale-100m-base](https://huggingface.co/HuggingFaceTB/nanowhale-100m-base) | 110,369,621 | `8ea74cc04bebfe7feeec74b29018884eec0265d3` | Apache-2.0 | From-scratch candidate; model card notes undertraining |
| [ChakradharS/Omyga-150m-base](https://huggingface.co/ChakradharS/Omyga-150m-base) | 149,341,696 | `71f84f441eb0c12eaec01013d982ac07720f3b88` | Not tagged | Custom Omyga architecture; license and loader review required |
| [OrisTeam/Aster-150M-v1.5](https://huggingface.co/OrisTeam/Aster-150M-v1.5) | 147,096,832 | `1d65c93c2dd90f3c82e73cc9c37b1ae09ac62833` | CC-BY-SA-4.0 | From-scratch base; custom Aster architecture; license review |
| [empero-ai/Quark-150M-128K-Base](https://huggingface.co/empero-ai/Quark-150M-128K-Base) | 165,254,528 | `37a275318ffd2deb30e1969a6b30286da591ff0b` | Apache-2.0 | Quark family; long-context variant, not independent of 32K family |
| [uctnlp/mzansilm-125m](https://huggingface.co/uctnlp/mzansilm-125m) | 125,008,384 | `c71f533843f713543bda7b926b1ed47387d7ab69` | Apache-2.0 | Language/regional track; inspect language coverage |
| [llm-jp/llm-jp-3-150m](https://huggingface.co/llm-jp/llm-jp-3-150m) | 152,318,464 | `b112feef602fff752e4dac4c30af6a2c2fa41c7a` | Apache-2.0 | Japanese track; do not mix into English-only ranking |
| [Safinul/Bangla-SLM-150M](https://huggingface.co/Safinul/Bangla-SLM-150M) | 155,344,128 | `2f6f78496180f022f296d9cc2e82a67fbf64e393` | Apache-2.0 | Bengali track; do not mix into English-only ranking |
| [gustavecortal/PhiloLM](https://huggingface.co/gustavecortal/PhiloLM) | 112,752,208 | `0fa265bce2b06f898ff86df36c28c0205d448345` | Apache-2.0 | Philosophy-domain candidate; domain-specific |
| [abhishekai/slm-125m-legal-base](https://huggingface.co/abhishekai/slm-125m-legal-base) | 125,848,320 | `9004f6da99e128d00d8212d6333d9df9cf7c0e2c` | Apache-2.0 | Legal/finance-domain candidate; domain-specific |
| [FWKV/SoLMo-100M-PR](https://huggingface.co/FWKV/SoLMo-100M-PR) | 99,617,792 | `73bd4742102c919dc1b9e4344fc38d4b2cc34a51` | Apache-2.0 | Recurrent-family candidate; architecture/loader review |
| [Meridian21Lab/concept-memory-140m-11.5bt](https://huggingface.co/Meridian21Lab/concept-memory-140m-11.5bt) | 141,506,176 | `f724d52f4ea6eedc83ba7478ca63dfb4048c22a1` | Apache-2.0 | Perceiver-AR family; verify model-card claims and loader |
| [AiRukua/Kilat2.0-150M-MoE-Base](https://huggingface.co/AiRukua/Kilat2.0-150M-MoE-Base) | 170,765,124 | `37015bc86d0dcc7c3c14fef4a54a60055cb297e7` | Apache-2.0 | MoE base; total vs active params must be reported separately |
| [Thox-ai/thox-micro-125m](https://huggingface.co/Thox-ai/thox-micro-125m) | 123,587,328 | `8583f24980a5263f20bcc097ef9b94d640d53d84` | Apache-2.0 | Llama-style base candidate; verify provenance |

## Parameter-count warning

The values above are Hub safetensors metadata, not the canonical count for fair parameter grouping. Tied/shared weights can be represented more than once in serialized metadata. GPT-2 is a concrete example: Hub metadata reports 137,022,720 while the loaded model's unique `sum(p.numel() for p in model.parameters())` is 124,439,808. For every candidate, record both:
1. Hub/safetensors metadata count;
2. loaded unique trainable/inference parameter count using the same deduplication rule.

For MoE candidates, record total parameters and per-token active parameters separately. Do not infer FLOPs from active parameter count; profile actual FLOPs, latency, throughput, and memory.

## Lineage and eligibility rules

- One independent model lineage counts once. Checkpoints, intermediate steps, instruct variants, adapters, quantizations, merges, and forks do not create new lineages.
- Keep English, Japanese, Bengali, and other language cohorts separate unless the evaluation is explicitly multilingual and all candidates satisfy the same language contract.
- Keep general-domain and legal/finance/philosophy/code-specialized models in separate strata or report their domain specialization explicitly.
- Do not include a candidate in the primary cohort until its model card, license file, immutable model and tokenizer revisions, architecture loader, and actual loaded parameter count are recorded.
- The search snapshot's parameter metadata and tags are discovery hints, not independent verification of training claims or license text.

## Next verification batch

1. Read README and LICENSE for every shortlisted candidate; extract pretraining corpus, token count, language, base/instruct status, and claimed provenance.
2. Inspect config and weight files; determine whether stock Transformers loads the model or custom code is required.
3. Pin tokenizer revision independently from model revision.
4. Run a zero-generation load test and record unique parameter count, load time, dtype, memory, and runtime versions.
5. Deduplicate lineages and promote only eligible candidates into the frozen UAGI-025 v2 evaluation matrix.
6. Expand the current three-model cohort toward at least 20 independently verifiable lineages before making a percentile or top-20% claim.

## Relationship to current results

The corrected three-model frozen candidate-likelihood run is documented in issue #27 and artifact run `48374399398`. This candidate queue does not change that result and does not add any unevaluated candidate to the ranking.
