# HF small-base candidate verification — 2026-12-10

This report records a first-pass, repository-level inspection of model cards, config files, declared licenses, dataset links and immutable Hub revisions. It is **not** a model quality ranking, runtime-load success report, or confirmation of the unique parameter count. The loader smoke workflow is running separately.

## First-pass priority queue

| Priority | Model | Hub parameter metadata | Revision | Declared training / data | Loader class | Track |
|---|---|---:|---|---|---|---|
| P0 | [GPT-Neo-125M](https://huggingface.co/EleutherAI/gpt-neo-125m) | 150,364,416 | `21def0189f5705e2521767faed922f1f15e7d7db` | Pile; card states 300B tokens | Stock GPTNeoForCausalLM | English dense base |
| P0 | [zero-125m](https://huggingface.co/tarpous/zero-125m) | 124,680,960 | `69f7b1e683fc0836d8a8499d0a953c4198b39304` | From scratch; 2.500B FineWeb-Edu tokens; fixed validation/test perplexity reported | OLMo2ForCausalLM; Transformers >=5.14.1 | English dense base |
| P0 | [TinyBrainBot-100M-v6-Base](https://huggingface.co/nkthebass/tinybrainbot-100m-v6-base) | 100,092,672 | `d156666135b41ede870cdbb2006b62ef6f5dd242` | From scratch; card states 39.6B tokens; lists ARC, HellaSwag, PIQA and ArithMark results | Stock LlamaForCausalLM | English dense base |
| P0 | [Supra2-100M-Base](https://huggingface.co/SupraLabs/Supra2-100M-Base) | 100,684,032 | `8a3b26d1ac58201bd016f571864aa95a28d02002` | From scratch; card states 30B English tokens | Qwen3ForCausalLM; Transformers >=5.14.1 | English dense base |
| P0 | [GPT-X3-150M](https://huggingface.co/AxiomicLabs/GPT-X3-150M) | 149,400,930 | `13307c688426ad6ab297cd3f616715d6363f003d` | From scratch; card states 75B compute tokens / ~187.5B raw tokens; six named data sources | Custom GPTX3ForCausalLM; Transformers >=5.5.3; remote code | English hybrid base; separate custom-architecture stratum |
| P1 | [openai-gpt (GPT-1)](https://huggingface.co/openai-community/openai-gpt) | 119,680,512 | `1e0d4f3028acbffb47fe933cea64619c5ec1a002` | Historical English pretraining; card links original paper and code | Stock OpenAIGPTLMHeadModel | Historical English dense baseline |
| P1 | [JackFram/llama-160m](https://huggingface.co/JackFram/llama-160m) | 162,417,792 | `aca9b687d1425f863dcf5de9a4c96e3fe36266dd` | Card reports Wikipedia + parts of C4-en and C4-realnewslike; no evaluation conducted | Stock LlamaForCausalLM | English dense base |
| P1 | [exnivo/tinybrain-100m-base](https://huggingface.co/exnivo/tinybrain-100m-base) | 103,385,856 | `4143473a61a9870c3f929f73c5bf78738c393552` | From scratch; linked 2B-token corpus; card says base, not instruct | Stock LlamaForCausalLM | English dense base |
| P1 | [Thox-micro-125m](https://huggingface.co/Thox-ai/thox-micro-125m) | 123,587,328 | `8583f24980a5263f20bcc097ef9b94d640d53d84` | From scratch; card says 123M and base/completion model | Stock LlamaForCausalLM | English dense base |
| P1 | [Omyga-150M Base](https://huggingface.co/ChakradharS/Omyga-150m-base) | 149,341,696 | `71f84f441eb0c12eaec01013d982ac07720f3b88` | From scratch; ~3B tokens; card reports loss/perplexity and several zero-shot tasks | Custom OmygaForCausalLM; remote code; Transformers 5.16.1 in config | English custom dense architecture |
| P1 | [Aster-150M-v1.5](https://huggingface.co/OrisTeam/Aster-150M-v1.5) | 147,096,832 | `1d65c93c2dd90f3c82e73cc9c37b1ae09ac62833` | From scratch; card states 50B tokens; 20-layer gated GQA design | Custom AsterForCausalLM; remote code | English custom dense architecture |
| P1 | [concept-memory-140m-11.5bt](https://huggingface.co/Meridian21Lab/concept-memory-140m-11.5bt) | 141,506,176 | `f724d52f4ea6eedc83ba7478ca63dfb4048c22a1` | From scratch; card states 11.5B tokens; related full-attention and alternative read-path checkpoints exist | Custom PerceiverARForCausalLM; remote code | English long-context architecture stratum |
| P1 | [Kilat2.0-150M-MoE-Base](https://huggingface.co/AiRukua/Kilat2.0-150M-MoE-Base) | 170,765,124 | `37015bc86d0dcc7c3c14fef4a54a60055cb297e7` | From scratch; card states 10B FineWeb-Edu tokens; total/active parameters differ | Custom KilatForCausalLM; remote code | MoE / recurrent-hybrid; separate active/total parameter reporting |
| P1 | [nanowhale-100m-base](https://huggingface.co/HuggingFaceTB/nanowhale-100m-base) | 110,369,621 | `8ea74cc04bebfe7feeec74b29018884eec0265d3` | From scratch; card states ~2.6B FineWeb-Edu tokens and explicitly describes undertraining | Custom DeepseekV4ForCausalLM; remote code; manual load instructions | MoE / MLA / hyper-connections; separate architecture stratum |
| P2 | [llm-jp-3-150m](https://huggingface.co/llm-jp/llm-jp-3-150m) | 152,318,464 | `b112feef602fff752e4dac4c30af6a2c2fa41c7a` | Japanese-English multilingual corpus; card states 2.1T total seen tokens across the model family | Stock LlamaForCausalLM; large vocab | Japanese/multilingual stratum, not English-only primary cohort |
| P2 | [MzansiLM-125M](https://huggingface.co/uctnlp/mzansilm-125m) | 125,008,384 | `c71f533843f713543bda7b926b1ed47387d7ab69` | From scratch; 3.8B-token, 11-language South African corpus; LREC 2026 card | Llama-compatible but documented Transformers 5 config incompatibility; use <5 per card | Multilingual / low-resource stratum |
| P2 | [Bangla-SLM-150M](https://huggingface.co/Safinul/Bangla-SLM-150M) | 155,344,128 | `2f6f78496180f022f296d9cc2e82a67fbf64e393` | From scratch; 1.11B Bengali-dominant tokens at pinned step-17000 | Stock LlamaForCausalLM | Bengali / low-resource stratum |
| P2 | [SoLMo-100M-PR](https://huggingface.co/FWKV/SoLMo-100M-PR) | 99,617,792 | `73bd4742102c919dc1b9e4344fc38d4b2cc34a51` | Card labels it pre-release and under-trained; target budget 5B tokens | Custom recurrent SSM; remote code | Recurrent architecture stratum |
| P2 | [Quark-150M-128K-Base](https://huggingface.co/empero-ai/Quark-150M-128K-Base) | 165,254,528 | `37a275318ffd2deb30e1969a6b30286da591ff0b` | Family continuation; card states ~506B tokens and 128K context extension | Custom QuarkForCausalLM; remote code | Long-context hybrid architecture stratum |

## Findings that materially affect cohort construction

1. **Best first loader cohort:** GPT-Neo-125M, zero-125m, TinyBrainBot-v6, Supra2-100M and GPT-X3-150M. The first four are stock architecture families; GPT-X3 is intentionally isolated as a custom architecture.
2. **The 100M–170M range is not one parameter bucket.** Use loaded unique parameter counts and predeclare bands; do not group solely by model names or Hub safetensors metadata.
3. **Training token budget varies by orders of magnitude.** GPT-Neo card claims 300B; zero-125m 2.5B; TinyBrainBot-v6 39.6B; Supra2 30B; GPT-X3 distinguishes 75B compute tokens from ~187.5B raw tokens. Record the precise card definition, not a normalized guess.
4. **Language cohorts must remain separate.** LLM-jp, MzansiLM and Bangla-SLM are useful research candidates but cannot be inserted into the English-only primary cohort without a common multilingual evaluation contract.
5. **Custom code is a distinct loader/architecture variable.** GPT-X3, Aster, Omyga, SoLMo, Quark, Kilat and nanowhale require dedicated loader checks. Their model-card claims and code are not treated as verified performance.
6. **Family/checkpoint deduplication matters.** Quark 32K/128K/1M variants and Meridian21Lab's same-data reading variants are not independent lineages. TinyBrainBot v6 is a continuation of v5.1, so count the family once. GPT-X series are one lineage unless documented provenance proves otherwise.

## Loader smoke matrix

A new GitHub Actions workflow was added at `.github/workflows/hf-small-base-loader-smoke.yml`. It pins model and tokenizer revisions and runs CPU load + held-out test-split greedy generation for five candidates in parallel:
- GPT-Neo-125M
- zero-125m
- TinyBrainBot-100M-v6
- Supra2-100M
- GPT-X3-150M

The workflow records actual loaded unique parameter count, resolved model/tokenizer revisions, load time, generation latency, per-task accuracy and raw generations. A pass means load and generation worked under the pinned runtime; it does not mean capability superiority.

## Formal promotion gates

A candidate enters the primary ranking matrix only after:
- exact model and tokenizer revisions are pinned;
- model and tokenizer load from the intended immutable revisions;
- actual unique loaded parameter count is captured and assigned to a predeclared size band;
- license file/card metadata is recorded;
- model-card training provenance and base/instruct status are recorded;
- architecture lineage and derivative relationships are deduplicated;
- task coverage and context length satisfy the same benchmark contract;
- generation and likelihood evaluation are both reported separately.

## First runtime smoke results — run 48381923266

The corrected loader workflow completed all five pinned models successfully.

| Model | Load/generate | Actual loaded unique parameters | Load time | CPU generated tokens/s |
|---|---|---:|---:|---:|
| GPT-Neo-125M | PASS | 125,198,592 | 4.93 s | 27.47 |
| zero-125m | PASS | 124,680,960 | 6.74 s | 40.51 |
| TinyBrainBot-100M-v6 | PASS | 100,092,672 | 3.74 s | 29.94 |
| Supra2-100M | PASS | 100,684,032 | 5.69 s | 49.83 |
| GPT-X3-150M | PASS | 149,400,930 | 6.35 s | 3.57 |

All four completed jobs used the pinned model and tokenizer revisions, Transformers/PyTorch CPU runtimes, and generated on 48 held-out test examples (16 new tokens maximum). Their strict exact-match score was 0/48 in this short generation smoke. That score is **not** a meaningful capability estimate: the run was designed to test loading and generation, has a tiny sample, a 16-token output cap, and the models are pretrained base checkpoints. Use the separate candidate-likelihood protocol for the primary cognitive diagnostic and later a dedicated generation benchmark with task-specific decoding and answer extraction.

GPT-X3 also loaded successfully with its custom remote-code architecture and the pinned Transformers 5.27 runtime. Its 215.35-second evaluation time and 3.57 generated tokens/s reflect this CPU fallback smoke configuration, not a fair architecture speed comparison. The observed GPT-Neo loaded unique parameter count (125,198,592) differs materially from its Hub safetensors metadata (150,364,416). This confirms why all parameter strata must use loaded unique parameter counts rather than Hub metadata. The load times and tokens/s above are runner-specific engineering telemetry, not a fair speed ranking across model families or Transformers versions.

Artifacts and logs: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48381923266

All five smoke jobs passed. This promotes the five candidates to the next frozen likelihood evaluation stage, but does not establish capability superiority.


## Final frozen candidate-likelihood matrix — run 48383005496

The formal 7-model × 3-seed × 3-split matrix completed successfully. All 21 model jobs and the aggregate job succeeded (22/22 jobs; zero failures). The aggregate artifact contains 63 summaries grouped into 21 model/split results.

- Workflow: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48383005496
- Aggregate artifact: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48383005496/artifacts/16325534865
- Dataset parity audit: **PASS**; 7 models, seeds 17/29/43, dev/test/OOD, 63 summaries, 9 within-model dataset-pair checks and 54 cross-model parity checks.
- Generator: `uagi-025-dataset-v2`; each model/split aggregates three seeds and 192 examples per seed.

### Candidate ranking accuracy (%)

| Model | Dev | Test | OOD |
|---|---:|---:|---:|
| GPT-Neo-125M | 53.65 | 49.13 | 42.19 |
| SmolLM2-135M | 48.44 | 46.70 | 45.83 |
| GPT-2 | 48.09 | 45.14 | 43.40 |
| TinyBrainBot-100M-v6 | 43.40 | 43.06 | 37.15 |
| AMD-Llama-135M | 42.19 | 41.84 | 31.42 |
| Supra2-100M | 39.76 | 37.50 | 41.84 |
| zero-125m | 29.86 | 28.99 | 38.72 |

Test/OOD 95% Student-t intervals (n=3 seeds; df=2) are wide and reflect seed variation only, not uncertainty over model lineages:
- GPT-Neo Test 49.13% [45.88, 52.39], OOD 42.19% [38.76, 45.61].
- SmolLM2 Test 46.70% [41.80, 51.60], OOD 45.83% [39.90, 51.76].
- GPT-2 Test 45.14% [43.16, 47.12], OOD 43.40% [39.45, 47.36].
- TinyBrainBot-v6 Test 43.06% [40.36, 45.75], OOD 37.15% [34.46, 39.85].
- AMD-Llama Test 41.84% [30.99, 52.69], OOD 31.42% [26.52, 36.32].
- Supra2 Test 37.50% [35.26, 39.74], OOD 41.84% [31.38, 52.30].
- zero-125m Test 28.99% [22.88, 35.11], OOD 38.72% [31.13, 46.30].

### Interpretation and limits

1. GPT-Neo leads Dev and Test; SmolLM2 leads OOD. No model leads all three splits.
2. The result is a frozen-base candidate-likelihood diagnostic, not free-form generation, general task accuracy, reasoning ability, or an AGI score. It does not support a global percentile or top-20% claim.
3. Per-task results expose a consistent weak area: sequential-transition candidate ranking is only about 5.2%–10.4% on Test across these models. This is a priority for protocol/task redesign and targeted capability work, not evidence that the other task scores generalize to open-ended reasoning.
4. The reported confidence intervals use only three dataset seeds. They do not estimate between-lineage uncertainty; seven model checkpoints are not enough for a robust global ranking.
5. Keep the corrected run and artifact as the formal baseline. Any earlier partial/preliminary tables are superseded by this completed 21-group aggregate.
6. The workflow run used commit `c950e1dcefddd791f9707caecfd25ba9b8075f0e`; this PR branch's current head at report update is `4498b85c2377c7934123d67ed5ec095315c2856f`. The evaluation result is tied to the former run commit, not silently attributed to the current PR head.

